import numpy as np
class Route:
    def __init__(self, nodes, days,attractions,restaurants,hotels, visiting_times, slack_windows, visited_attractions = [],visited_hotels = None, visited_restaurants = None):
        """
        :param nodes: NumPy array of visited node IDs.
        :param days: NumPy array of day assignments for each node.
        :param visiting_times: NumPy array of computed visiting (start) times.
        :param slack_windows: NumPy array of slack times (late_time - visiting_time).
        """
        self.nodes = nodes
        self.days = days
        self.visiting_times = visiting_times
        self.slack_windows = slack_windows
        self.slack_forward = None  
        self.visited_attractions = visited_attractions
        self.visited_hotels = visited_hotels
        self.visited_restaurants = visited_restaurants

        self.unvisited_attractions = attractions
        self.unvisited_hotels = hotels
        self.unvisited_restaurants = restaurants.astype(np.str_)
        self.order = np.arange(len(nodes))
        
    def print_route(self):
        headers = ["Node", "Day", "Visit Time", "Slack Window", "Slack Forward"]
        
    
        node_len = max(len(str(node)) for node in np.append(self.nodes, headers[0]))
        day_len = max(len(str(day)) for day in np.append(self.days, headers[1]))
        time_len = max(len(f"{time:.2f}") for time in np.append(self.visiting_times, 0))  # Compare with 0 for numeric fields
        time_len = max(time_len, len(headers[2]))  # Ensure header fits
        slack_win_len = max(len(f"{slack:.2f}") for slack in np.append(self.slack_windows, 0))
        slack_win_len = max(slack_win_len, len(headers[3]))
        slack_fwd_len = max(len(f"{slack:.2f}") for slack in np.append(self.slack_forward, 0))
        slack_fwd_len = max(slack_fwd_len, len(headers[4]))        

        
        # Print headers
        print(f"{headers[0]:<{node_len}} | {headers[1]:<{day_len}} | "
            f"{headers[2]:>{time_len}} | {headers[3]:>{slack_win_len}} | "
            f"{headers[4]:>{slack_fwd_len}}")
        print("-" * (node_len + day_len + time_len + slack_win_len + slack_fwd_len + 8))
        
        # Print each row
        for node, day, time, slack_win, slack_fwd in zip(
            self.nodes, self.days, self.visiting_times, self.slack_windows, self.slack_forward
        ):
            print(f"{node:<{node_len}} | {day:<{day_len}} | "
                f"{time:>{time_len}.2f} | {slack_win:>{slack_win_len}.2f} | "
                f"{slack_fwd:>{slack_fwd_len}.2f}")
    

    
    def get_total_prizes(self, problem_data):
        """
        Calculate total prizes for the route.
        """
        total_prize = 0.0
        for i in range(1, len(self.nodes)):  # Start at 1 to skip starting depot
            node = self.nodes[i]
            k = i - 1  # Position starts at 0
            if k < problem_data.total_prize.shape[0]:  # Ensure k is within bounds
                node_idx = problem_data.node_to_index[node]
                total_prize += problem_data.total_prize[k, node_idx]
        return total_prize

    def get_total_costs(self, problem_data):
        """
        Calculate total travel costs between consecutive nodes.
        """
        if len(self.nodes) < 2:
            return 0
        costs = sum(problem_data.c[problem_data.node_to_index[self.nodes[i-1]], 
                                  problem_data.node_to_index[self.nodes[i]]]
                    for i in range(1, len(self.nodes)))
        return costs

    def get_current_time(self):
        """
        Return the total time (last visiting time).
        """
        return self.visiting_times[-1] if len(self.visiting_times) > 0 else 0

    def update_schedule(self, problem_data):
        
        """
        Compute visiting times and slacks sequentially for correctness.
        - visiting_times[i]: max(earliest arrival from i-1, early_time[i])
        - slack_windows[i]: late_time[i] - visiting_time[i]
        - slack_forward[i]: early_time[i+1] - (visiting_time[i] + service_time[i] + travel_time[i,i+1])
        """
        n = len(self.nodes)
        
        # Precompute indices
        node_indices = np.array([problem_data.node_to_index[node] for node in self.nodes])
        day_indices = np.array([problem_data.day_to_index[day] for day in self.days])
        
        # Extract data
        early_times = problem_data.a[day_indices, node_indices]
        late_times = problem_data.b[day_indices, node_indices]
        service_times = problem_data.d[node_indices]
        travel_times = np.zeros(n)
        travel_times[1:] = problem_data.e[node_indices[:-1], node_indices[1:]]
        
        # Compute visiting times sequentially
        vt = np.zeros(n)
        vt[0] = early_times[0]  # Start at departure's early time
        
        for i in range(1, n):
            earliest_arrival = vt[i-1] + service_times[i-1] + travel_times[i]
            vt[i] = max(earliest_arrival, early_times[i])
        
        # Compute slacks
        slack_windows = late_times - vt
        slack_forward = np.zeros(n)
        slack_forward[:-1] = np.maximum(0,early_times[1:] - (vt[:-1] + service_times[:-1] + travel_times[1:]))
        slack_forward[-1] = 0
        
        # Store results
        self.visiting_times = vt
        self.slack_windows = slack_windows
        self.slack_forward = slack_forward
        
        # Check feasibility
        if np.any(slack_windows < 0):
            raise ValueError("Schedule is infeasible: visiting times exceed late times.")

    def generate_additions(self, problem_data):
        """
        Generate addition neighborhood and return the neighborhood object.
        
        Args:
            problem_data: Problem data object.
        
        Returns:
            AdditionsNeighborhood object with generated data as attributes.
        """
        neighborhood = nb.AdditionsNeighborhood(self, problem_data)
        neighborhood.generate()
        return neighborhood
    
    def generate_removals(self, problem_data):
        """
        Generate removal neighborhood and return the neighborhood object.
        
        Args:
            problem_data: Problem data object.
        
        Returns:
            RemovalsNeighborhood object with generated data as attributes.
        """
        neighborhood = nb.RemovalsNeighborhood(self, problem_data)
        neighborhood.generate()
        return neighborhood
    
    def generate_swaps(self, problem_data):
        """
        Generate swap neighborhood and return the neighborhood object.
        
        Args:
            problem_data: Problem data object.
        
        Returns:
            SwapNeighborhood object with generated data as attributes.
        """
        neighborhood = nb.SwapsNeighborhood(self, problem_data)
        neighborhood.generate()
        return neighborhood
    
    def generate_replaces(self,problem_data):
        """
        Generate replace neighborhood and return the neighborhood object.
        
        Args:
            problem_data: Problem data object.
        
        Returns:
            Replaceneighborhood object with generated data as attributes.
        """
        neighborhood = nb.ReplaceNeighborhood(self, problem_data)
        neighborhood.generate()
        return neighborhood
                
    def generate_insertions(self, problem_data,debug: bool = False):
        """
        Generate insertion neighborhood and return the neighborhood object.
        
        Args:
            problem_data: Problem data object.
        
        Returns:
            InsertionsNeighborhood object with generated data as attributes.
        """
        neighborhood = nb.InsertionsNeighborhood(self, problem_data)
        neighborhood.generate(debug)
        return neighborhood

    def is_feasible_insertion(self,problem_data, attraction, pos,debug=False):
        """Check if inserting attraction at pos in route is feasible using slacks."""

        prev_idx = problem_data.node_to_index[self.nodes[pos - 1]]
        attr_idx = problem_data.node_to_index[attraction]
        next_idx = problem_data.node_to_index[self.nodes[pos]]
        day = self.days[pos]

        beg_i = self.visiting_times[pos - 1]
        old_beg_j = self.visiting_times[pos]
        d_i = problem_data.d[prev_idx]
        d_u = problem_data.d[attr_idx]
        e_iu = problem_data.e[prev_idx, attr_idx]
        e_uj = problem_data.e[attr_idx, next_idx]
        early_u = problem_data.get_early_time(day, attraction)
        late_u = problem_data.get_late_time(day, attraction)
        beg_u = max(beg_i + d_i + e_iu, early_u)
        if not (early_u <= beg_u <= late_u):
            if debug:    
                print("Insertion of u impossible due to constraint: early_u <= beg_u <= late_u","\n",
                  f"early_u = {early_u}" ,
                  f"beg_u = {beg_u}" ,
                  f"late_u = {late_u}")
            
            return False

        early_j = problem_data.get_early_time(day, self.nodes[pos])
        late_j = problem_data.get_late_time(day, self.nodes[pos])
        beg_j = max(beg_u + d_u + e_uj, early_j)
        if not (early_j <= beg_j <= late_j):
            if debug:
                print("Insertion of u impossible due to constraint: early_j <= beg_j <= late_j","\n",
                  f"early_j = {early_j}" ,
                  f"beg_j = {beg_j}" ,
                  f"late_j = {late_j}")
            return False

        added_time = max(beg_j - old_beg_j, 0)
        slack_j = self.slack_windows[pos]
        if added_time > slack_j:
            return False

        # check forward on node j --> does not account if j itself is going to get late
        #forward_on_i = self.slack_forward[pos-1]
        #delay = added_time if forward_on_i  < 0 else max(added_time -  forward_on_i, 0)
        #if delay == 0:  # Early exit if no downstream impact
        #    return True

        current_delay = added_time    
        for k in range(pos, len(self.nodes)):
    
            if self.slack_windows[k] < current_delay:
                if debug:
                    print(f"Slack on node of position {k} ({self.nodes[k]}) vioted. \n",
                      f"Impossible to fit delay of {current_delay} on window of {self.slack_windows[k]}") 
        
                return False
            current_delay = max(current_delay - self.slack_forward[k], 0)
            
            if current_delay == 0:
                break  # No further propagation needed
        
        return current_delay <= self.slack_windows[-1]

import neighborhood as nb
