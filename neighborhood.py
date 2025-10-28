import numpy as np
from route import Route

class Neighborhood:
    def __init__(self, route, problem_data):
        """
        Base class for neighborhood generation.
        
        Args:
            route: Route object with nodes, visiting_times, etc.
            problem_data: Object with node_to_index, c, total_prize, d, e, get_early_time, get_late_time.
        """
        self.route = route
        self.problem_data = problem_data

    def print_attributes(self):
        """
        Print all instance attributes with their names and values.
        """
        print(f"Attributes of {self.__class__.__name__}:")
        for attr_name, attr_value in self.__dict__.items():
            # Handle numpy arrays and large objects gracefully
            if isinstance(attr_value, np.ndarray):
                value_str = f"np.ndarray(shape={attr_value.shape}, dtype={attr_value.dtype})"
                if attr_value.size > 0:  # Show first few elements if not empty
                    value_list = attr_value[:attr_value.size].tolist()

                    rounded_value_list = [elem if type(elem) == str else "%.2f" % elem for elem in value_list]
                    value_str += f", Values: {rounded_value_list}"
            else:
                value_str = str(attr_value)
            print(f"  {attr_name}: {value_str}")

    def generate(self):
        """
        Generate neighborhood moves and store results as attributes.
        To be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement generate()")
    
    def _sort_by_gain(self, gain, *arrays):
        """
        Sort arrays by descending gain.
        
        Args:
            gain: Array of gain values.
            *arrays: Additional arrays to sort (e.g., positions, times).
        
        Returns:
            Tuple of sorted arrays.
        """
        sorted_indices = np.argsort(gain)[::-1]
        return tuple(arr[sorted_indices] for arr in (gain, *arrays))
    
    def _set_empty_attributes(self):
        self.sorted_attractions = np.array([])
        self.sorted_positions = np.array([])
        self.sorted_gain = np.array([])
        self.sorted_beg_u = np.array([])
        self.sorted_beg_j = np.array([])
        self.sorted_added_times = np.array([])
        self.sorted_service_times_u = np.array([])
        self.sorted_travel_from = np.array([])
        self.sorted_early_j = np.array([])
    
class AdditionsNeighborhood(Neighborhood):
    def __init__(self, route, problem_data):
        """
        Neighborhood for adding unvisited attractions to the route.
        
        Args:
            route: Route object.
            problem_data: Problem data object.
        """
        super().__init__(route, problem_data)
        # Initialize attributes to None
        self.sorted_attractions = None
        self.sorted_positions = None
        self.sorted_gain = None
        self.sorted_beg_u = None
        self.sorted_beg_j = None
        self.sorted_added_times = None
        self.sorted_service_times_u = None
        self.sorted_travel_from = None
        self.sorted_early_j = None

    def generate(self,debug=False):
        """
        Generate addition moves for unvisited attractions and store as attributes.
        """
        if len(self.route.unvisited_attractions) == 0 :
            if debug:
                print("NO ADDITIONS POSSIBLE: NO UNVISITED ATTRACTIONS")
            self.sorted_attractions = np.array([])
            self.sorted_positions = np.array([])
            self.sorted_gain = np.array([])
            self.sorted_beg_u = np.array([])
            self.sorted_beg_j = np.array([])
            self.sorted_added_times = np.array([])
            self.sorted_service_times_u = np.array([])
            self.sorted_travel_from = np.array([])
            self.sorted_early_j = np.array([])
            return
        
        # Generate all possible insertion points (excluding start and end)
        attraction_indices = np.arange(len(self.route.unvisited_attractions))
        position_indices = np.arange(1, len(self.route.nodes)) 
        attraction_grid, position_grid = np.meshgrid(attraction_indices, position_indices, indexing='ij')
        attraction_flat = attraction_grid.ravel()
        position_flat = position_grid.ravel()
        attractions = self.route.unvisited_attractions[attraction_flat]

        # Node data
        previous_nodes = self.route.nodes[position_flat - 1]
        next_nodes = self.route.nodes[position_flat]
        attraction_node_indices = np.array([self.problem_data.node_to_index[a] for a in attractions])
        previous_node_indices = np.array([self.problem_data.node_to_index[n] for n in previous_nodes])
        next_node_indices = np.array([self.problem_data.node_to_index[n] for n in next_nodes])
        
        feasible_found = False
        
        gain = []
        feasible_attractions = []
        feasible_positions = []
        old_prize = self.route.get_total_prizes(self.problem_data)
        old_costs = self.route.get_total_costs(self.problem_data)

        for i in range(len(attractions) - 1 , -1, -1):
            pos = position_flat[i]

            if not self.route.is_feasible_insertion(self.problem_data,attractions[i],pos):
                attractions = np.delete(attractions,i)
                position_flat = np.delete(position_flat,i)
                continue
            
            # Double check if insertions are feasable and calculate their prize 
            attraction = attractions[i]
            feasible_attractions.append(attraction)
            feasible_positions.append(pos)
            pos = position_flat[i]
            new_nodes = np.insert(self.route.nodes, pos, attraction)
            new_days = np.insert(self.route.days, pos, self.route.days[pos])

            temp_route = Route(
                nodes=new_nodes,
                days=new_days,
                attractions=np.setdiff1d(self.route.unvisited_attractions, [attraction]),
                restaurants=self.route.unvisited_restaurants,
                hotels=self.route.unvisited_hotels,
                visiting_times=np.zeros_like(new_nodes,dtype='int64'),
                slack_windows=np.zeros_like(new_nodes,dtype='int64'))
            
            try:
                temp_route.update_schedule(self.problem_data)  # Feasibility check
            except ValueError:

                attractions = np.delete(attractions,i)
                position_flat = np.delete(position_flat,i)
                continue  # Skip infeasible swaps

            temp_route.slack_forward = np.zeros_like(new_nodes,dtype='int64')
            new_prize = temp_route.get_total_prizes(self.problem_data)
            new_costs = temp_route.get_total_costs(self.problem_data)

            gain.append((new_prize - new_costs) - (old_prize - old_costs))

        gain = np.array(gain)
        attractions = np.array(feasible_attractions)
        position_flat = np.array(feasible_positions)

        if len(attractions) == 0 :
            if debug: 
                print("NO FEASABLE ADDITIONS FOUND")
            self._set_empty_attributes()
            return

        (
            self.sorted_gain,
            self.sorted_attractions,
            self.sorted_positions,
        ) = self._sort_by_gain(
            gain,
            attractions,
            position_flat,
        )


class RemovalsNeighborhood(Neighborhood):
    def __init__(self, route, problem_data):
        """
        Neighborhood for removing visited attractions from the route.
        
        Args:
            route: Route object.
            problem_data: Problem data object.
        """
        super().__init__(route, problem_data)
        # Initialize attributes matching the original tuple
        self.sorted_attractions = None
        self.sorted_positions = None
        self.sorted_gain = None
        self.sorted_beg_j = None
        self.sorted_reduced_times = None
    
    def generate(self,debug=False):
        """
        Generate removal moves for visited attractions and store as attributes.
        """
        if len(self.route.visited_attractions) == 0 :
            if debug:
                print(f"NO VISITED ATTRACTIONS, NO FEASIBLE REMOVAL NEIGHBOURS")
            self._set_empty_attributes()
            return
        
        position_indices = np.array([np.where(self.route.nodes == attr)[0][0] for attr in self.route.visited_attractions])
        if len(position_indices) == 0 :
            if debug:
                print("NO REMOVALS POSSIBLE: NO VISITED ATTRACTIONS")
            self.sorted_attractions = np.array([])
            self.sorted_positions = np.array([])
            self.sorted_gain = np.array([])
            self.sorted_beg_j = np.array([])
            self.sorted_reduced_times = np.array([])
            return
        
        position_flat = position_indices
        attractions = self.route.nodes[position_flat]
        previous_nodes = self.route.nodes[position_flat - 1]
        next_nodes = self.route.nodes[position_flat + 1]
        
        attraction_node_indices = np.array([self.problem_data.node_to_index[a] for a in attractions])

        previous_node_indices = np.array([self.problem_data.node_to_index[n] for n in previous_nodes])
        next_node_indices = np.array([self.problem_data.node_to_index[n] for n in next_nodes])
        
        # Costs
        cost_to = self.problem_data.c[previous_node_indices, attraction_node_indices]
        cost_from = self.problem_data.c[attraction_node_indices, next_node_indices]
        cost_new = self.problem_data.c[previous_node_indices, next_node_indices]
        reduced_costs = cost_to + cost_from - cost_new

        original_prize = self.route.get_total_prizes(self.problem_data)
        prize_decreases = []

        for i in range(len(attractions)):
            # Usar conjuntos reais em vez de placeholder
            new_unvisited = np.append(self.route.unvisited_attractions, attractions[i])
            new_visited = np.setdiff1d(self.route.visited_attractions, [attractions[i]])
            
            temp_route = Route(
                nodes=np.delete(self.route.nodes, position_flat[i]),
                days=np.delete(self.route.days, position_flat[i]),
                attractions=new_unvisited,
                restaurants=self.route.unvisited_restaurants,
                hotels=self.route.unvisited_hotels,
                visiting_times=None,
                slack_windows=None
            )
            temp_route.update_schedule(self.problem_data)
            prize_decreases.append(temp_route.get_total_prizes(self.problem_data) - original_prize)

        gain = reduced_costs + np.array(prize_decreases)

        # Time adjustments (for feasibility)
        service_times_at_previous = self.problem_data.d[previous_node_indices]
        travel_to = self.problem_data.e[previous_node_indices, attraction_node_indices]
        travel_from = self.problem_data.e[attraction_node_indices, next_node_indices]
        travel_new = self.problem_data.e[previous_node_indices, next_node_indices]
        beginning_time_at_previous = self.route.visiting_times[position_flat - 1]
        old_beginning_time_at_next = self.route.visiting_times[position_flat]
        days = self.route.days[position_flat]
        early_time_at_next = np.array([self.problem_data.get_early_time(days[i], next_nodes[i]) for i in range(len(next_nodes))])
        new_beginning_time_at_next = np.maximum(
            beginning_time_at_previous + service_times_at_previous + travel_new,
            early_time_at_next
        )
        reduced_times = np.maximum(old_beginning_time_at_next - new_beginning_time_at_next, 0)  # Time saved

        # Sort and assign to attributes
        (
            self.sorted_gain,
            self.sorted_attractions,
            self.sorted_positions,
            self.sorted_beg_j,
            self.sorted_reduced_times
        ) = self._sort_by_gain(
            gain,
            attractions, position_flat,
            new_beginning_time_at_next,
            reduced_times
        )

class SwapsNeighborhood(Neighborhood):
    def __init__(self, route, problem_data):
        """
        Neighborhood for swapping non-adjacent visited attractions in the route.
        
        Args:
            route: Route object.
            problem_data: Problem data object.
        """
        super().__init__(route, problem_data)
        self.sorted_position_k = None
        self.sorted_position_m = None
        self.sorted_gain = None
        self.sorted_new_beginning_time_at_k = None
        self.sorted_new_beginning_time_at_m = None
        self.sorted_added_times = None  # Now an array of [k_change, m_change] per swap
        self.sorted_service_times_at_k = None
        self.sorted_service_times_at_m = None
        self.sorted_travel_from_k_to_successor = None
        self.sorted_travel_from_m_to_successor = None
        self.sorted_early_time_at_m = None
    
    def generate(self,debug=False):
        """
        Generate swap moves for visited attractions and store as attributes.
        Ensures feasibility via temporary route and schedule update.
        """
        if len(self.route.visited_attractions) < 2 :
            if debug:
                print('NO SWAPS AS ATTRACTIONS LIST IS TOO SMALL')
            self._set_empty_attributes()
            return

        # Get positions of visited attractions
        positions = np.array([np.where(self.route.nodes == node)[0][0] for node in self.route.visited_attractions])
        k_indices, m_indices = np.triu_indices(len(positions), k=0)
        position_k = positions[k_indices]
        position_m = positions[m_indices]

        # Filter non-adjacent swaps
        non_adjacent_mask = position_m - position_k > 0
        position_k = position_k[non_adjacent_mask]
        position_m = position_m[non_adjacent_mask]

        if len(position_k) == 0 :
            if debug:
                print('NO AVAILABLE FOR ATTRACTIONS')
            self._set_empty_attributes()
            return

        # Day constraint: Restaurants and hotels must stay on the same day
        node_at_k = self.route.nodes[position_k]
        node_at_m = self.route.nodes[position_m]
        day_at_k = self.route.days[position_k]
        day_at_m = self.route.days[position_m]
        is_restaurant_k = np.isin(node_at_k, np.concatenate([self.route.visited_restaurants, self.route.unvisited_restaurants]))
        is_hotel_k = np.isin(node_at_k, np.concatenate([self.route.visited_hotels, self.route.unvisited_hotels]))
        is_restaurant_m = np.isin(node_at_m, np.concatenate([self.route.visited_restaurants, self.route.unvisited_restaurants]))
        is_hotel_m = np.isin(node_at_m, np.concatenate([self.route.visited_hotels, self.route.unvisited_hotels]))
        day_constraint = (is_restaurant_k | is_hotel_k | is_restaurant_m | is_hotel_m) & (day_at_k != day_at_m)
        valid_mask = ~day_constraint

        # Apply mask
        position_k = position_k[valid_mask]
        position_m = position_m[valid_mask]
        node_at_k = node_at_k[valid_mask]
        node_at_m = node_at_m[valid_mask]
        day_at_k = day_at_k[valid_mask]
        day_at_m = day_at_m[valid_mask]

        if len(position_k) == 0 :
            if debug:
                print('NO VALID SWAPS AFTER DAY CONSTRAINTS')
            self._set_empty_attributes()
            return

        # Initialize lists for feasible swaps
        feasible_gains ,feasible_position_k ,feasible_position_m ,feasible_new_beginning_time_at_k ,feasible_new_beginning_time_at_m ,feasible_added_times ,feasible_service_times_at_k ,feasible_service_times_at_m ,feasible_travel_from_k_to_successor ,feasible_travel_from_m_to_successor ,feasible_early_time_at_m = [], [], [], [], [], [], [], [], [], [], []

        # Evaluate each swap for feasibility and gain
        old_cost = self.route.get_total_costs(self.problem_data)
        old_prize = self.route.get_total_prizes(self.problem_data)

        for i in range(len(position_k)):
            k = position_k[i]
            m = position_m[i]

            # Simulate the swapped route
            new_nodes = self.route.nodes.copy()
            new_days = self.route.days.copy()
            new_nodes[k], new_nodes[m] = new_nodes[m], new_nodes[k]  # Swap nodes and days do not swap

            # Create temporary route
            temp_route = Route(
                nodes=new_nodes,
                days=new_days,
                attractions=self.route.unvisited_attractions,
                restaurants=self.route.unvisited_restaurants,
                hotels=self.route.unvisited_hotels,
                visiting_times=None,
                slack_windows=None
            )

            try:
                temp_route.update_schedule(self.problem_data)  # Feasibility check
            except ValueError:

                continue 

            # Compute gain (costs - cost)
            new_cost = temp_route.get_total_costs(self.problem_data)
            new_prize = temp_route.get_total_prizes(self.problem_data)
            change_in_prize = new_prize - old_prize
            change_in_cost = new_cost - old_cost

            gain = change_in_prize - change_in_cost

            # Compute timing information
            index_node_k = self.problem_data.node_to_index[node_at_m[i]]  # Node at m goes to k
            index_node_m = self.problem_data.node_to_index[node_at_k[i]]  # Node at k goes to m
            index_pred_k = self.problem_data.node_to_index[self.route.nodes[k - 1]]
            index_succ_k = self.problem_data.node_to_index[self.route.nodes[k + 1]]
            index_pred_m = self.problem_data.node_to_index[self.route.nodes[m - 1]]
            index_succ_m = self.problem_data.node_to_index[self.route.nodes[m + 1]]

            service_time_k = self.problem_data.d[index_node_k]
            service_time_m = self.problem_data.d[index_node_m]
            travel_pred_to_k = self.problem_data.e[index_pred_k, index_node_k]
            travel_k_to_succ = self.problem_data.e[index_node_k, index_succ_k]
            travel_pred_to_m = self.problem_data.e[index_pred_m, index_node_m]
            travel_m_to_succ = self.problem_data.e[index_node_m, index_succ_m]

            early_time_m = self.problem_data.get_early_time(day_at_k[i], node_at_k[i])  # Node at k now at m

            feasible_gains.append(gain)
            feasible_position_k.append(k)
            feasible_position_m.append(m)
            feasible_new_beginning_time_at_k.append(temp_route.visiting_times[k])
            feasible_new_beginning_time_at_m.append(temp_route.visiting_times[m])
            feasible_added_times.append([
                max(temp_route.visiting_times[k] - self.route.visiting_times[k], 0) +
                max(temp_route.visiting_times[k + 1] - self.route.visiting_times[k + 1], 0),
                max(temp_route.visiting_times[m] - self.route.visiting_times[m], 0) +
                max(temp_route.visiting_times[m + 1] - self.route.visiting_times[m + 1], 0)
            ])
            feasible_service_times_at_k.append(service_time_k)
            feasible_service_times_at_m.append(service_time_m)
            feasible_travel_from_k_to_successor.append(travel_k_to_succ)
            feasible_travel_from_m_to_successor.append(travel_m_to_succ)
            feasible_early_time_at_m.append(early_time_m)

        if not feasible_gains:
            if debug:
                print('NO FEASIBLE SWAPS FOUND')
            self._set_empty_attributes()
            return

        feasible_gains = np.array(feasible_gains)
        feasible_position_k = np.array(feasible_position_k)
        feasible_position_m = np.array(feasible_position_m)
        feasible_new_beginning_time_at_k = np.array(feasible_new_beginning_time_at_k)
        feasible_new_beginning_time_at_m = np.array(feasible_new_beginning_time_at_m)
        feasible_added_times = np.array(feasible_added_times)  # Shape: (n_swaps, 2)
        feasible_service_times_at_k = np.array(feasible_service_times_at_k)
        feasible_service_times_at_m = np.array(feasible_service_times_at_m)
        feasible_travel_from_k_to_successor = np.array(feasible_travel_from_k_to_successor)
        feasible_travel_from_m_to_successor = np.array(feasible_travel_from_m_to_successor)
        feasible_early_time_at_m = np.array(feasible_early_time_at_m)

        sort_indices = np.argsort(feasible_gains)[::-1]
        self.sorted_gain = feasible_gains[sort_indices]
        self.sorted_position_k = feasible_position_k[sort_indices]
        self.sorted_position_m = feasible_position_m[sort_indices]
        self.sorted_new_beginning_time_at_k = feasible_new_beginning_time_at_k[sort_indices]
        self.sorted_new_beginning_time_at_m = feasible_new_beginning_time_at_m[sort_indices]
        self.sorted_added_times = feasible_added_times[sort_indices]
        self.sorted_service_times_at_k = feasible_service_times_at_k[sort_indices]
        self.sorted_service_times_at_m = feasible_service_times_at_m[sort_indices]
        self.sorted_travel_from_k_to_successor = feasible_travel_from_k_to_successor[sort_indices]
        self.sorted_travel_from_m_to_successor = feasible_travel_from_m_to_successor[sort_indices]
        self.sorted_early_time_at_m = feasible_early_time_at_m[sort_indices]
    
    def _set_empty_attributes(self):
        self.sorted_position_k = np.array([])
        self.sorted_position_m = np.array([])
        self.sorted_gain = np.array([])
        self.sorted_new_beginning_time_at_k = np.array([])
        self.sorted_new_beginning_time_at_m = np.array([])
        self.sorted_added_times = np.array([])  # Empty 2D array will be shape (0, 2) when used
        self.sorted_service_times_at_k = np.array([])
        self.sorted_service_times_at_m = np.array([])
        self.sorted_travel_from_k_to_successor = np.array([])
        self.sorted_travel_from_m_to_successor = np.array([])
        self.sorted_early_time_at_m = np.array([])
class InsertionsNeighborhood(Neighborhood):
    def __init__(self, route, problem_data):
        """
        Neighborhood for relocating nodes from position k to k' within the route.
        Restaurants and hotels stay on their day; hotel moves shift in-between nodes' days if no R or H present.
        
        Args:
            route: Route object.
            problem_data: Problem data object.
        """
        super().__init__(route, problem_data)
        self.sorted_position_k = None
        self.sorted_new_position_k = None
        self.sorted_gain = None
        self.sorted_new_beginning_time_at_k = None
        self.sorted_added_times = None
        self.sorted_service_times_at_k = None
        self.sorted_travel_from_k_to_successor = None
        self.sorted_early_time_at_next = None

    def _set_empty_attributes(self):
        self.sorted_position_k = np.array([])
        self.sorted_new_position_k = np.array([])
        self.sorted_gain = np.array([])
        self.sorted_new_beginning_time_at_k = np.array([])
        self.sorted_added_times = np.array([])
        self.sorted_service_times_at_k = np.array([])
        self.sorted_travel_from_k_to_successor = np.array([])
        self.sorted_early_time_at_next = np.array([])

    def generate(self,debug=False):
        if len(self.route.nodes) < 4 :
            if debug:
                print('NO INSERTIONS POSSIBLE: ROUTE TOO SMALL')
            self._set_empty_attributes()
            return

        # Generate all possible insertion pairs
        valid_positions = np.arange(1, len(self.route.nodes) - 2)  # Exclude depots
        k_indices, k_prime_indices = np.meshgrid(valid_positions, valid_positions, indexing='ij')
        k_flat = k_indices.ravel()
        k_prime_flat = k_prime_indices.ravel()

        # Exclude k == k'
        non_adjacent_mask = np.abs(k_flat - k_prime_flat) > 1
        valid_mask = (k_flat != k_prime_flat) & non_adjacent_mask
        k_flat = k_flat[valid_mask]
        k_prime_flat = k_prime_flat[valid_mask]

        # Day constraint for R and H at k'
        nodes_at_k = self.route.nodes[k_flat]
        is_restaurant = np.isin(nodes_at_k, np.concatenate([self.route.visited_restaurants, self.route.unvisited_restaurants]))
        is_hotel = np.isin(nodes_at_k, np.concatenate([self.route.visited_hotels, self.route.unvisited_hotels]))
        valid_mask = ~is_hotel
        k_flat = k_flat[valid_mask]
        k_prime_flat = k_prime_flat[valid_mask]
        nodes_at_k = nodes_at_k[valid_mask]
        is_restaurant = is_restaurant[valid_mask]

        days_at_k = self.route.days[k_flat]
        days_at_new_pos_k_plus_1 = np.where(
            k_prime_flat + 1 < len(self.route.nodes),
            self.route.days[k_prime_flat + 1],
            self.route.days[k_prime_flat]
        )
        day_constraint = (is_restaurant) & (days_at_k != days_at_new_pos_k_plus_1)
        valid_mask = ~day_constraint
        k_flat = k_flat[valid_mask]
        k_prime_flat = k_prime_flat[valid_mask]
        nodes_at_k = nodes_at_k[valid_mask]
        is_restaurant = is_restaurant[valid_mask]

        nodes_at_new_pos_k_plus_1 = np.where(
                        k_prime_flat + 1 < len(self.route.nodes),
                        self.route.nodes[k_prime_flat + 1],
                        self.route.nodes[k_prime_flat])
        
        is_hotel_at_new_pos_k_plus_1 = np.isin(nodes_at_new_pos_k_plus_1, np.concatenate([self.route.visited_hotels, self.route.unvisited_hotels]))
        restaurant_after_hotel = is_restaurant & is_hotel_at_new_pos_k_plus_1
        valid_mask = ~restaurant_after_hotel
        k_flat = k_flat[valid_mask]
        k_prime_flat = k_prime_flat[valid_mask]


        if len(k_flat) == 0 :
            if debug:
                print('NO VALID INSERTIONS AVAILABLE')
            self._set_empty_attributes()
            return

        # Lists to store all feasible insertions
        feasible_gains = []
        feasible_k = []
        feasible_k_prime = []
        feasible_new_beg_k = []
        feasible_added_times = []
        feasible_service_times = []
        feasible_travels = []
        feasible_early_next = []

        # Evaluate each insertion for feasibility and gain
        for i in range(len(k_flat)):
            k = k_flat[i]
            k_prime = k_prime_flat[i]

            if k < k_prime:
                new_nodes = np.concatenate([self.route.nodes[:k], 
                                            self.route.nodes[k+1:k_prime+1], 
                                            [self.route.nodes[k]], 
                                            self.route.nodes[k_prime+1:]])
                
                new_days = np.concatenate([self.route.days[:k], 
                                        self.route.days[k+1:k_prime+1], 
                                        [self.route.days[k_prime+1] if k_prime+1 < len(self.route.days) else self.route.days[k_prime]], 
                                        self.route.days[k_prime+1:]])                
            else:
                new_nodes = np.concatenate([self.route.nodes[:k_prime], 
                                            [self.route.nodes[k]], 
                                            self.route.nodes[k_prime:k], 
                                            self.route.nodes[k+1:]])
                new_days = np.concatenate([self.route.days[:k_prime], 
                                        [self.route.days[k_prime+1] if k_prime+1 < len(self.route.days) else self.route.days[k_prime]], 
                                        self.route.days[k_prime:k], 
                                        self.route.days[k+1:]])

            # Create a temporary route and check feasibility
            temp_route = Route(
                nodes=new_nodes,
                days=new_days,
                attractions=self.route.unvisited_attractions,
                restaurants=self.route.unvisited_restaurants,
                hotels=self.route.unvisited_hotels,
                visiting_times=None,
                slack_windows=None
            )
                        
            try:
                temp_route.update_schedule(self.problem_data)  # Feasibility check
                #temp_route.print_route()
            except ValueError:
                continue  # Skip infeasible moves

            # Compute gain (prize - cost)
            old_cost = self.route.get_total_costs(self.problem_data)
            new_cost = temp_route.get_total_costs(self.problem_data)
            change_in_cost = new_cost - old_cost

            old_prize = self.route.get_total_prizes(self.problem_data)
            new_prize = temp_route.get_total_prizes(self.problem_data)
            change_in_prize = new_prize - old_prize

            
            gain = change_in_prize - change_in_cost

            # Store feasible move data
            feasible_gains.append(gain)
            feasible_k.append(k)
            feasible_k_prime.append(k_prime)
            feasible_new_beg_k.append(temp_route.visiting_times[k_prime])
            feasible_added_times.append(temp_route.get_current_time() - self.route.get_current_time())
            feasible_service_times.append(self.problem_data.d[self.problem_data.node_to_index[new_nodes[k_prime]]])
            feasible_travels.append(self.problem_data.e[self.problem_data.node_to_index[new_nodes[k_prime]], self.problem_data.node_to_index[new_nodes[k_prime + 1]]])
            feasible_early_next.append(self.problem_data.get_early_time(new_days[k_prime + 1], new_nodes[k_prime + 1]))

        # If no feasible moves found
        if not feasible_gains :
            if debug:
                print('NO FEASIBLE INSERTIONS FOUND')
            self._set_empty_attributes()
            return

        # Convert to NumPy arrays and sort by gain (descending order)
        feasible_gains = np.array(feasible_gains)
        feasible_k = np.array(feasible_k)
        feasible_k_prime = np.array(feasible_k_prime)
        feasible_new_beg_k = np.array(feasible_new_beg_k)
        feasible_added_times = np.array(feasible_added_times)
        feasible_service_times = np.array(feasible_service_times)
        feasible_travels = np.array(feasible_travels)
        feasible_early_next = np.array(feasible_early_next)

        # Sort by gain in descending order
        sort_indices = np.argsort(feasible_gains)[::-1]
        self.sorted_gain = feasible_gains[sort_indices]
        self.sorted_position_k = feasible_k[sort_indices]
        self.sorted_new_position_k = feasible_k_prime[sort_indices]
        self.sorted_new_beginning_time_at_k = feasible_new_beg_k[sort_indices]
        self.sorted_added_times = feasible_added_times[sort_indices]
        self.sorted_service_times_at_k = feasible_service_times[sort_indices]
        self.sorted_travel_from_k_to_successor = feasible_travels[sort_indices]
        self.sorted_early_time_at_next = feasible_early_next[sort_indices]


class ReplaceNeighborhood(Neighborhood):
    def __init__(self, route, problem_data):
        """
        Neighborhood for replacing visited nodes with unvisited nodes of the same type.
        Restaurants and hotels must be visitable on the same day as the replaced node.
        
        Args:
            route: Route object.
            problem_data: Problem data object.
        """
        super().__init__(route, problem_data)
        self.sorted_position_k = None
        self.sorted_new_node = None
        self.sorted_gain = None
        self.sorted_new_beginning_time_at_k = None
        self.sorted_added_times = None
        self.sorted_service_times_at_k = None
        self.sorted_travel_from_k_to_successor = None
        self.sorted_early_time_at_k = None

    def _set_empty_attributes(self):
        self.sorted_position_k = np.array([])
        self.sorted_new_node = np.array([], dtype=str)
        self.sorted_gain = np.array([])
        self.sorted_new_beginning_time_at_k = np.array([])
        self.sorted_added_times = np.array([])
        self.sorted_service_times_at_k = np.array([])
        self.sorted_travel_from_k_to_successor = np.array([])
        self.sorted_early_time_at_k = np.array([])

    def generate(self,debug=False):
        """
        Generate replacement moves for visited nodes with unvisited nodes of the same type.
        Ensures restaurants and hotels are visitable on the same day.
        """
        # Check for valid visited-unvisited pairs
        has_attractions = len(self.route.visited_attractions) > 0 and len(self.route.unvisited_attractions) > 0
        has_restaurants = len(self.route.visited_restaurants) > 0 and len(self.route.unvisited_restaurants) > 0
        has_hotels = len(self.route.visited_hotels) > 0 and len(self.route.unvisited_hotels) > 0
        
        if not (has_attractions or has_restaurants or has_hotels) :
            if debug:
                print('NO REPLACEMENTS POSSIBLE: NO VALID VISITED-UNVISITED PAIRS')
            self._set_empty_attributes()
            return
    
        all_visited = np.concatenate([
            self.route.visited_attractions,
            self.route.visited_restaurants,
            self.route.visited_hotels
        ], dtype=str)  # Shape: (n_visited_total,)

        if len(all_visited) == 0 :
            if debug:
                print('NO VISITED NODES TO REPLACE')
            self._set_empty_attributes()
            return
        
        node_indices = np.arange(len(self.route.nodes))
        positions_mask = np.isin(self.route.nodes, all_visited)
        positions = node_indices[positions_mask]  # Shape: (n_visited,)
        visited_nodes = self.route.nodes[positions]  # Shape: (n_visited,)

        # Node types for visited nodes
        node_types = np.full_like(visited_nodes, 'attraction', dtype='<U10')
        node_types[np.isin(visited_nodes, self.route.visited_restaurants)] = 'restaurant'
        node_types[np.isin(visited_nodes, self.route.visited_hotels)] = 'hotel'

        # Get days for visited nodes
        days = self.route.days[positions]
        # Lists to store feasible replacements
        feasible_positions ,feasible_new_nodes,feasible_gains,feasible_new_beg_times,feasible_added_times,feasible_service_times,feasible_travels,feasible_early_times = [],[],[],[],[],[],[],[]
        # Generate replacements
        for pos, node, node_type, day in zip(positions, visited_nodes, node_types, days):
            
            # Get candidate replacements based on type and day
            if node_type == 'attraction':
                candidates = self.route.unvisited_attractions
            elif node_type == 'restaurant':
                open_restaurants, _ = self.problem_data.get_open_restaurants(day)
                candidates = np.intersect1d(self.route.unvisited_restaurants, open_restaurants)
            elif node_type == 'hotel':
                open_hotels, _ = self.problem_data.get_open_hotels(day)
                candidates = np.intersect1d(self.route.unvisited_hotels, open_hotels)

            if len(candidates) == 0:
                continue

            for new_node in candidates:
                # Create temporary route with replacement
                new_nodes = self.route.nodes.copy()
                new_nodes[pos] = new_node

                # Update visited/unvisited sets
                temp_visited = {
                    'attraction': self.route.visited_attractions,
                    'restaurant': self.route.visited_restaurants,
                    'hotel': self.route.visited_hotels
                }
                temp_unvisited = {
                    'attraction': self.route.unvisited_attractions,
                    'restaurant': self.route.unvisited_restaurants,
                    'hotel': self.route.unvisited_hotels
                }
                
                temp_visited[node_type] = np.setdiff1d(temp_visited[node_type], [node])
                temp_visited[node_type] = np.union1d(temp_visited[node_type], [new_node])
                temp_unvisited[node_type] = np.setdiff1d(temp_unvisited[node_type], [new_node])
                temp_unvisited[node_type] = np.union1d(temp_unvisited[node_type], [node])

                # Create temporary route
                temp_route = Route(
                    nodes=new_nodes,
                    days=self.route.days,
                    attractions=temp_unvisited['attraction'],
                    restaurants=temp_unvisited['restaurant'],
                    hotels=temp_unvisited['hotel'],
                    visiting_times=None,
                    slack_windows=None
                )

                # Check feasibility
                try:
                    temp_route.update_schedule(self.problem_data)
                except ValueError:
                    continue

                # Calculate gain
                old_cost = self.route.get_total_costs(self.problem_data)
                new_cost = temp_route.get_total_costs(self.problem_data)
                old_prize = self.route.get_total_prizes(self.problem_data)
                new_prize = temp_route.get_total_prizes(self.problem_data)
                gain = (new_prize - old_prize) - (new_cost - old_cost)

                # Store feasible replacement
                feasible_positions.append(pos)
                feasible_new_nodes.append(new_node)
                feasible_gains.append(gain)
                feasible_new_beg_times.append(temp_route.visiting_times[pos])
                feasible_added_times.append(temp_route.get_current_time() - self.route.get_current_time())
                feasible_service_times.append(self.problem_data.d[self.problem_data.node_to_index[new_node]])
                feasible_travels.append(self.problem_data.e[self.problem_data.node_to_index[new_node], 
                                     self.problem_data.node_to_index[temp_route.nodes[pos + 1]]])
                feasible_early_times.append(self.problem_data.get_early_time(day, new_node))

        if not feasible_gains:
            print('NO FEASIBLE REPLACEMENTS FOUND')
            self._set_empty_attributes()
            return

        # Convert to arrays and sort by gain
        self.sorted_position_k = np.array(feasible_positions)
        self.sorted_new_node = np.array(feasible_new_nodes, dtype=str)
        self.sorted_gain = np.array(feasible_gains)
        self.sorted_new_beginning_time_at_k = np.array(feasible_new_beg_times)
        self.sorted_added_times = np.array(feasible_added_times)
        self.sorted_service_times_at_k = np.array(feasible_service_times)
        self.sorted_travel_from_k_to_successor = np.array(feasible_travels)
        self.sorted_early_time_at_k = np.array(feasible_early_times)

        # Sort by gain in descending order
        sort_indices = np.argsort(self.sorted_gain)[::-1]
        self.sorted_position_k = self.sorted_position_k[sort_indices]
        self.sorted_new_node = self.sorted_new_node[sort_indices]
        self.sorted_gain = self.sorted_gain[sort_indices]
        self.sorted_new_beginning_time_at_k = self.sorted_new_beginning_time_at_k[sort_indices]
        self.sorted_added_times = self.sorted_added_times[sort_indices]
        self.sorted_service_times_at_k = self.sorted_service_times_at_k[sort_indices]
        self.sorted_travel_from_k_to_successor = self.sorted_travel_from_k_to_successor[sort_indices]
        self.sorted_early_time_at_k = self.sorted_early_time_at_k[sort_indices]