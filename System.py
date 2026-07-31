import copy
import json
import os
import sys
import time

import networkx as nx

from Client import Client
from Communicationlink import CommunicationLink
from DecoderBlock import DecoderBlock
from Server import Server
from Swarm import Swarm


class System:
    """
    An autonomous entity that manages a particular run of the
    simulation. A system houses clients, servers, communication links,
    decoder blocks and swarms, and a simulation run consists of a
    unique combination of these entities and system properties such as
    topology and routing/selection policies.
    - Initializes the system based on user input and/or configuration.
    - Runs the time-stepped simulation, calling each swarm to process
      its time step.
    - Initializes graphs or other data structures to represent the
      topology.
    - Constructs swarms based on topology policy and other system
      properties.
    """
    def __init__(
            self,
            system_id,
            system_init,
            num_clients=None,
            num_servers=None,
            servers_list=None,
            clients_list=None,
            DecoderBlock_list=None,
            commlinks_list=None,
            swarms_list=None,
            # <--- NEW: optional pre-built swarms
            max_token_length=None,
            routing_policy=None,
            topology_policy=None,
            selection_strategy_at_servers=None,
            topology_dict=None,
            config_filename='config_simulation.json'
    ):
        """Constructor for the system class.

        :param num_clients: Number of clients to create (if not
        provided externally).
        :param num_servers: Number of servers to create (if not
        provided externally).
        :param servers_list: Pre-built list of Server objects
        (optional).
        :param clients_list: Pre-built list of Client objects
        (optional).
        :param commlinks_list: Pre-built list of CommunicationLink
        objects (optional).
        :param swarms: If provided, we skip building servers/links
        randomly and use these swarms
                   to gather servers, clients, and links. Each Swarm
                   has .servers, .clients, .comm_links.
        :param max_token_length: Maximum token length used for clients.
        :param routing_policy: e.g. "round_robin" or
        "min_cost_max_flow".
        :param topology_policy: Placeholder for how we build or
        interpret the topology.
        :param selection_strategy_at_servers: e.g. "FIFO",
        "longest_time_not_seen", etc.
        :param config_filename: JSON config with extra simulation
        parameters.
        """
        config_path = os.path.join(os.path.dirname(__file__), config_filename)
        with open(config_path, 'r') as config_file:
            config_simulation = json.load(config_file)

        self.max_token_length = (
            max_token_length
            if max_token_length is not None
            else config_simulation['system_properties']['max_sequence_length']
            if (
                'system_properties' in config_simulation and
                'max_sequence_length' in config_simulation['system_properties']
            )
            else None
        )
        self.routing_policy = (
            routing_policy
            if routing_policy is not None
            else config_simulation.get('routing_policy', None)
        )
        self.topology_policy = (
            topology_policy
            if topology_policy is not None
            else config_simulation.get('topology_policy', None)
        )
        self.selection_strategy_at_servers = (
            selection_strategy_at_servers
            if selection_strategy_at_servers is not None
            else config_simulation['server_properties']['selection_strategy']
            if (
                'server_properties' in config_simulation and
                'selection_strategy' in config_simulation['server_properties']
            )
            else None
        )
        self.num_swarms = (
            len(swarms_list)
            if swarms_list
            else config_simulation.get('num_swarms', 2)
        )
        self.swarms = swarms_list
        self.system_id = system_id
        self.system_init = system_init
        self.d_model = config_simulation.get('d_model', 512)  # Default to 512 if not specified
        self.precision = (
            config_simulation.get('precision', 16)
        )
        self.num_decoder_blocks = (
            len(DecoderBlock_list)
            if DecoderBlock_list
            else config_simulation.get('num_Decoder_Blocks', 2)
        )
        self.DecoderBlock_list = DecoderBlock_list
        self.num_clients = (
            len(clients_list)
            if clients_list
            else config_simulation.get('num_clients', None)
        )
        self.num_servers = (
            len(servers_list)
            if servers_list
            else config_simulation.get('num_servers', None)
        )
        # Could be None or a list of Swarm objects
        # The final sets of servers/clients/links in the entire system:
        self.servers = servers_list if servers_list else []
        self.clients = clients_list if clients_list else []
        self.communication_links = commlinks_list if commlinks_list else []
        self.reduced_communication_links = []

        # Possibly load config
        self.config_filename = config_filename
        self.config = self._load_config(self.config_filename)

        # Build or store a topology graph if needed. If you want an NX
        # graph from swarms or from servers/links, do it here.
        self.topology_dict = topology_dict
        self.topology = None

    def make_system_init(self):
        """
        Initializes the system based on the 'system_init' parameter.
        Only supports "server_commlink_object_based" initialization
        for now.
        """
        pass
    
    def set_routing_policy(self):
        """
        Sets the routing policy for the system. This is a placeholder
        function and should be implemented based on the specific routing
        policies you want to support.
        """
        if self.routing_policy:
            for cli in self.clients:
                cli.routing_policy = self.routing_policy

    def _assign_decoder_blocks_to_servers(self, server_swarm_dict):
        """
        Assign decoder blocks to servers in a round-robin fashion.

        :param server_swarm_dict: A dictionary which stores swarm IDs as
                                  keys and "num_decoder_blocks" and
                                  "server_ids" as values.
        """
        num_total_blocks = 0
        for sw_id, swarm_info in server_swarm_dict.items():
            if sw_id == 0:
                continue
            num_decoder_blocks = swarm_info["num_decoder_blocks"]

            for srv_id in swarm_info["server_ids"]:
                for srv in self.servers:
                    if srv.server_id == srv_id:
                        if (self.DecoderBlock_list and
                            self.num_decoder_blocks == len(self.DecoderBlock_list)):
                            for block in self.DecoderBlock_list:
                                if (
                                    num_total_blocks
                                    <= block.block_id
                                    < num_total_blocks + num_decoder_blocks
                                ):
                                    srv.assign_decoder_block(copy.deepcopy(block))
                                    break
                        else:
                            for block_id in range(num_total_blocks,
                                                  num_total_blocks + num_decoder_blocks):
                                decoder_block = DecoderBlock(block_id=block_id)
                                srv.assign_decoder_block(decoder_block)
            num_total_blocks += num_decoder_blocks

    def _init_from_swarms(self):
        """
        Gather all servers/clients/communication links from the provided
        swarms.
        Also store the swarms in a dictionary keyed by their ID.
        """
        self.swarms_dict = {}  # { swarm_id -> Swarm(...) }
        for sw in self.swarms:
            self.swarms_dict[sw.swarm_id] = sw
            # Add servers
            for srv in sw.servers:
                if srv not in self.servers:
                    self.servers.append(srv)
            # Add clients
            for cli in sw.clients:
                if cli not in self.clients:
                    self.clients.append(cli)
            # Add comm links
            for link in sw.comm_links:
                if link not in self.communication_links:
                    self.communication_links.append(link)

    def _load_config(self, filename):
        """
        Simple helper to load the JSON config file, or return an empty
        dict if not found.

        :param filename: Path to the JSON config file.
        """
        try:
            with open(filename, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            return {}
        except json.JSONDecodeError:
            return {}

    def _init_entities(self):
        """
        Internal helper to initialize client and server objects if they
        are not already populated.
        """
        # If we have no clients_list but user said 'num_clients',
        # create them
        if self.num_clients is not None and len(self.clients) < self.num_clients:
            for c_id in range(len(self.clients), self.num_clients):
                client = Client(client_id=c_id)
                self.clients.append(client)

        # If we have no servers_list but user said 'num_servers',
        # create them
        if self.num_servers is not None and len(self.servers) < self.num_servers:
            for s_id in range(len(self.servers), self.num_servers):
                server = Server(server_id=s_id)
                self.servers.append(server)

    def _init_comm_links(self):
        """
        Internal helper to generate random communication links if none
        exist.
        In a real scenario, you might have a specific deterministic or
        user-defined topology.
        """
        link_id = 0
        # Connect each client to each server with random latency
        for client in self.clients:
            for server in self.servers:
                link = CommunicationLink(link_id, client, server)
                self.communication_links.append(link)
                link_id += 1
        # Optionally connect servers among themselves
        for i in range(len(self.servers)):
            for j in range(i+1, len(self.servers)):
                link = CommunicationLink(link_id, self.servers[i], self.servers[j])
                self.communication_links.append(link)
                link_id += 1

    def _init_decoder_blocks(self):
        """
        Internal helper to initialize decoder blocks if they are not
        already populated.
        """
        # If we have no decoder_blocks_list but user said
        # 'num_decoder_blocks', create them
        if (self.num_decoder_blocks is not None and
            len(self.DecoderBlock_list) < self.num_decoder_blocks):
            for db_id in range(len(self.DecoderBlock_list), self.num_decoder_blocks):
                decoder_block = DecoderBlock(block_id=db_id)
                self.DecoderBlock_list.append(decoder_block)

    def _create_topology_graph(self):
        """
        Builds an NX DiGraph from the known servers/links/clients.
        """
        # Basic example:
        G = nx.DiGraph()

        # For each Server, add server_in -> server_out edge
        for srv in self.servers:
            s_in = f"server_{srv.server_id}_in"
            s_out = f"server_{srv.server_id}_out"
            G.add_node(s_in)
            G.add_node(s_out)
            G.add_edge(s_in, s_out, object=srv)

        # For each Client, just add a node labeled "client_{id}"
        for cli in self.clients:
            c_label = f"client_{cli.id}"
            G.add_node(c_label)

        # For each CommunicationLink, interpret from_entity -> to_entity
        # to the corresponding node labels (server_X_out or server_X_in or client_X).
        for link in self.reduced_communication_links:
            src_label = self._entity_to_label(link.from_entity, suffix="_out")
            dst_label = self._entity_to_label(link.to_entity, suffix="_in")
            G.add_node(src_label)
            G.add_node(dst_label)
            G.add_edge(src_label, dst_label, object=link)

        self.topology = G
        return G

    def _entity_to_label(self, entity, suffix=""):
        """
        Utility to convert an entity (Server, Client, or string) into
        a node label for the NX topology. For servers, use
        server_{id}_{suffix}.
        For clients, use client_{id}.
        For anything else, just str(entity).
        """
        if isinstance(entity, Server):
            return f"server_{entity.server_id}{suffix}"
        elif isinstance(entity, Client):
            return f"client_{entity.id}"
        else:
            return str(entity)

    def _init_clients_with_swarms(self):
        """
        Optionally provide each client a reference to all swarms or
        the entire topology.
        This is optional and depends on your usage.
        """
        # If you want to pass the final swarms list to each client:
        if self.swarms:
            for cli in self.clients:
                if hasattr(cli, "add_swarms"):
                    cli.add_swarms(self.swarms)
        # If you want to pass the built topology:
        if self.topology:
            for cli in self.clients:
                if hasattr(cli, "add_topology"):
                    cli.add_topology(self.topology)

    def init_arrival_queues(self):
        """
        Initializes arrival queues for all communication links within
        the system. Implemented in ThreadedSystem.
        """
        pass

    def _find_from_topology_dict_comm_link(self, server_swarm_dict):
        """
        Find all communication links between neighboring swarms.
        Links are directed from lower swarm ID to higher swarm ID.
        """
       # if "comm_link_ids" not in server_swarm_dict[sw_id]:
        #    server_swarm_dict[sw_id]["comm_link_ids"] = []

        server_swarm_keys = sorted(server_swarm_dict.keys())
        for sw_id in server_swarm_keys:
            if sw_id + 1 in server_swarm_dict:
                current_swarm_info = server_swarm_dict[sw_id]
                next_swarm_info = server_swarm_dict[sw_id + 1]
                print(f"Swarm {sw_id} info: {current_swarm_info}")
                print(f"Swarm {sw_id + 1} info: {next_swarm_info}")

                for srv_id in current_swarm_info["server_ids"]:
                    for srv_id_next in next_swarm_info["server_ids"]:
                        for srv in self.servers:
                            if srv.server_id == srv_id:
                                for comm_link in self.communication_links:
                                    if (isinstance(comm_link.from_entity, Server) and
                                        isinstance(comm_link.to_entity, Server) and 
                                        comm_link.from_entity.server_id == srv_id and
                                        comm_link.to_entity.server_id == srv_id_next):
                                            self.reduced_communication_links.append(comm_link)

    def _create_full_swarms(self, server_swarm_dict):
        """
        Create swarms with all servers and clients.
        """
        all_clients_swarm = Swarm(swarm_id=0, servers=[], clients=self.clients, comm_links=[])
        for client in self.clients:
            for link in self.reduced_communication_links[:]:
                if link.from_entity == client:
                    all_clients_swarm.comm_links.append(link)
                    self.reduced_communication_links.remove(link)

        self.swarms.append(all_clients_swarm)

        for sw_id, swarm_info in server_swarm_dict.items():
            servers = []
            comm_links = []
            for srv_id in swarm_info["server_ids"]:
                for srv in self.servers:
                    if srv.server_id == srv_id:
                        servers.append(srv)

            for link in self.reduced_communication_links[:]:
                if link.from_entity in servers:
                    comm_links.append(link)
                    self.reduced_communication_links.remove(link)

            swarm = Swarm(swarm_id=sw_id, servers=servers, clients=[], comm_links=comm_links)

            self.swarms.append(swarm)

        # Raise an error if reduced_communication_links is not empty
        if self.reduced_communication_links:
            raise ValueError(
                "Reduced communication links is not empty after creating full swarms."
            )

        for swarm in self.swarms:
            self.reduced_communication_links.extend(swarm.comm_links)

        for client in self.clients:
            client.add_swarms(self.swarms)

    def _find_comm_link_between_two_servers(self, server_id_tuple):
        """
        Find all communication links between servers and returns them.
        """
        links = []
        for link in self.communication_links:
            if (
                isinstance(link.from_entity, Server) and
                isinstance(link.to_entity, Server) and
                (link.from_entity.server_id, link.to_entity.server_id) == server_id_tuple
            ):
                links.append(link)
        return links

    def _find_client_comm_links_from_topology_dict(self, server_swarm_dict):
        """
        Find all communication links between clients and servers, and
        among servers.
        :return: A list of communication links within the system.
        """
        min_swarm_id = min(server_swarm_dict.keys())
        max_swarm_id =  max(server_swarm_dict.keys())

        current_swarm_info = server_swarm_dict[min_swarm_id]
        for srv_id in current_swarm_info["server_ids"]:
            for client in self.clients:
                for srv in self.servers:
                    if srv.server_id == srv_id:
                        for comm_link in self.communication_links:
                            if (
                                isinstance(comm_link.from_entity, Client) and
                                isinstance(comm_link.to_entity, Server) and 
                                comm_link.from_entity.client_id == client.client_id and
                                comm_link.to_entity.server_id == srv_id
                            ):
                                self.reduced_communication_links.append(comm_link)

        current_swarm_info = server_swarm_dict[max_swarm_id]
        for srv_id in current_swarm_info["server_ids"]:
            for client in self.clients:
                for srv in self.servers:
                    if srv.server_id == srv_id:
                        for comm_link in self.communication_links:
                            if (
                                isinstance(comm_link.from_entity, Server) and
                                isinstance(comm_link.to_entity, Client) and
                                comm_link.to_entity.client_id == client.client_id and
                                comm_link.from_entity.server_id == srv_id
                            ):
                                self.reduced_communication_links.append(comm_link)

    def swarm_process_main(self, swarm, quantum, num_steps):
        """
        Wrapper function for processing a swarm's time steps, relevant
        for multithreaded systems and implemented in ThreadedSystem.
        """
        pass

    def run_time_steps(self, steps=1000, time_quantum=0.1, start_time=0.1):
        """
        Runs a time-stepped simulation. For each step:
          1) Process time step on each comm link
          2) Process time step on each server
          3) Process time step on each client
        Returns the final time after all steps. Further adapted in
        ThreadedSystem.
        """
        current_time = start_time
        for _ in range(steps):
            for swarm in reversed(self.swarms):
                swarm.process_time_step(time_quantum=time_quantum, current_time=current_time)
            current_time += time_quantum
        return current_time

    def run_time_steps_perf(self, steps=1000, time_quantum=0.1, start_time=0.1):
        """
        Evaluates real-time performance of run_time_steps. All output
        is suppressed except for periodic performance updates.
        """
        current_time = start_time
        previous_time = start_time
        wall_start = time.perf_counter()
        wall_origin = wall_start
        with open(os.devnull, 'w') as devnull:
            for _ in range(steps):
                sys.stdout = devnull
                for swarm in reversed(self.swarms):
                    swarm.process_time_step(time_quantum=time_quantum, current_time=current_time)
                current_time += time_quantum
                wall_end = time.perf_counter()
                if wall_end - wall_start >= 1.0:
                    sps = ((current_time - previous_time) / time_quantum) / (wall_end - wall_start)
                    sys.stdout = sys.__stdout__
                    print(
                        f"No. of steps per second = {sps:.2f}. "
                        f"Time = {wall_end - wall_origin:.0f}s"
                    )
                    sys.stdout = devnull
                    previous_time = current_time
                    wall_start = wall_end
            sys.stdout = sys.__stdout__
        return current_time

    # -----------------------------------------------------------------
    # MIP to assign servers -> swarms (original example). Now it only
    # runs if you are not already giving swarms from outside, or if
    # you want to reassign them.
    # -----------------------------------------------------------------

    def flush_terminated_jobs(self, client, system_log_dir):
        """
        Flushes terminated jobs from a client to disk. Implemented in
        ThreadedSystem.
        """
        pass

    def flush_all_clients(self, system_log_dir):
        """
        Flushes terminated jobs for all clients to disk. Implemented in
        ThreadedSystem.
        """
        pass
