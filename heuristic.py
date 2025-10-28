import numpy as np
from route import Route

def vectorized_feasible_hotel(route, candidate_hotels, day, problem_data):
    """
    For each candidate hotel r, compute its potential visiting time if inserted
    just before the arrival node A (which is always "0") in the continuous route,
    and compute the resulting new visiting time for A.
    Let:
      P = route.nodes[-2]  (the node immediately before A)
      A = route.nodes[-1]  (the arrival node, always "0")
      base_time = route.visiting_times[-2]
    Then for each candidate hotel r:
      candidate_arrival = base_time + get_time(P, r)
      candidate_visit   = max(candidate_arrival, get_early_time(day, r)) + get_service_time(r)
      arrival_at_A     = candidate_visit + get_time(r, A)
      new_A_visit      = max(arrival_at_A, get_early_time(day, A)) + get_service_time(A)
    r is feasible if:
      candidate_visit <= get_late_time(day, r)
      and (get_late_time(day, A) - new_A_visit) > 0.
    """
    day_label = str(day)
    # Set previous node P and arrival node A.
    P = route.nodes[-2]
    A = route.nodes[-1]
    base_time = route.visiting_times[-2]
    # For each candidate hotel r:
    candidate_early = np.array([problem_data.get_early_time(day_label, r) for r in candidate_hotels])
    candidate_late  = np.array([problem_data.get_late_time(day_label, r) for r in candidate_hotels])
    # Compute arrival at candidate from P.
    travel_P_r = np.array([problem_data.get_time(P, r) for r in candidate_hotels])
    candidate_arrival = base_time + travel_P_r
    candidate_visit = np.maximum(candidate_arrival, candidate_early)
    # Compute new visiting time for A if r is inserted.
    hotel_early = problem_data.get_early_time(day_label, A)
    travel_r_A = np.array([problem_data.get_time(r, A) for r in candidate_hotels])
    candidate_arrival_A = candidate_visit + travel_r_A
    new_A_visit = np.maximum(candidate_arrival_A, hotel_early)
    arrival_late = problem_data.get_late_time(day_label, A)
    new_A_slack = arrival_late - new_A_visit
    feas = (candidate_visit <= candidate_late) & (new_A_slack > 0)
    return feas

def vectorized_feasible_restaurant(route, candidate_restaurants, day,restaurant_insertion_pos, problem_data):
    """
    For each candidate restaurant r, compute its potential visiting time if inserted
    before the hotel for that day.

    For each candidate restaurant r:
      candidate_arrival = base_time + get_time(P, r)
      candidate_visit   = max(candidate_arrival, get_early_time(day, r)) + get_service_time(r)
      arrival_at_H     = candidate_visit + get_time(r, H)
      new_H_visit      = max(arrival_at_H, get_early_time(day, H)) + get_service_time(H)

    r is feasible if:
      candidate_visit <= get_late_time(day, r)
      and (get_late_time(day, H) - new_H_visit) > 0.
    """
    day_label = str(day)
    # Determine the insertion point.
    # Here we assume that if the route length is > 2, a hotel exists.
    P = route.nodes[restaurant_insertion_pos-1]
    next = route.nodes[restaurant_insertion_pos]
    base_time = route.visiting_times[restaurant_insertion_pos-1]
    candidate_early = np.array([problem_data.get_early_time(day_label, r) for r in candidate_restaurants])
    candidate_late  = np.array([problem_data.get_late_time(day_label, r) for r in candidate_restaurants])
    travel_P_r = np.array([problem_data.get_time(P, r) for r in candidate_restaurants])
    candidate_arrival = base_time + travel_P_r
    candidate_visit = np.maximum(candidate_arrival, candidate_early)
    next_early = problem_data.get_early_time(day_label, next)
    travel_r_new = np.array([problem_data.get_time(r, next) for r in candidate_restaurants])
    candidate_arrival_new = candidate_visit + travel_r_new
    new_new_visit = np.maximum(candidate_arrival_new, next_early)
    next_late = problem_data.get_late_time(day_label, next)
    new_new_slack = next_late - new_new_visit
    feas = (candidate_visit <= candidate_late) & (new_new_slack > 0)
    return feas

class Heuristic:
    """
    Manages heuristic-based route initialization and optimization for MPTPPP.
    """
    def __init__(self, problem_data, T,cost_weight=1.0, time_weight=1.0,prize_weight=1.0):
        """
        :param problem_data: ProblemData instance with problem parameters.
        :param T: Number of days in the planning horizon.
        """
        self.problem_data = problem_data
        self.T = T
        self.route = None
        self.cost_weight = cost_weight
        self.time_weight = time_weight
        self.prize_weight = prize_weight

    def initialize_feasable(self,method='farthest_hotel'):
        while self.route is None:
            try:
                self.initialize()
            except:
                continue
        return self.route


    def initialize(self, method="farthest_hotel"):
        """
        Initialize a route using the specified method.
        :param method: Initialization method name (e.g., "farthest_hotel").
        :return: Initialized Route object.
        """
        if method == "farthest_hotel":
            # --- Phase 1: Build hotel-only route ---
            nodes = np.array(["0", "0"], dtype='U10')
            attractions = self.problem_data.attraction_ids
            hotels = self.problem_data.hotel_ids
            restaurants = self.problem_data.restaurant_ids

            days = np.array([str(x) for x in [1, self.T]])
            route = Route(nodes, days,attractions,restaurants,hotels, None, None)
            route.update_schedule(self.problem_data)
            
            # Insert hotels for days 1 to T-1
            for t in range(1, self.T):
                day_label = str(t)
                open_hotels, _ = self.problem_data.get_open_hotels(day_label)
                if open_hotels.size == 0:
                    print(f"No open hotels for day {day_label}.")
                    continue
                hotel_insertion_pos = len(route.nodes) - 1

                feas_mask = vectorized_feasible_hotel(route, open_hotels, day_label, self.problem_data)
                feasible_hotels = open_hotels[feas_mask]
                if feasible_hotels.size == 0:
                    print(f"No feasible hotel for day {day_label}.")
                    continue
                
                penultimate_node = route.nodes[-2]
                penultimate_idx = self.problem_data.node_to_index[penultimate_node]
                candidate_indices = np.array([self.problem_data.node_to_index[h] for h in feasible_hotels])
                distances = self.problem_data.c[penultimate_idx, candidate_indices]
                best_hotel = feasible_hotels[np.argmax(distances)]
                
                route.nodes = np.insert(route.nodes, hotel_insertion_pos, best_hotel)
                route.unvisited_hotels = np.setdiff1d(route.unvisited_hotels, best_hotel)
                route.days = np.insert(route.days, hotel_insertion_pos, day_label)
                route.order = np.arange(len(route.nodes))
                route.update_schedule(self.problem_data)

            # --- Phase 2: Insert restaurants ---
            for t in range(1, self.T + 1):
                day_label = str(t)
                open_restaurants, _ = self.problem_data.get_open_restaurants(day_label)
                if open_restaurants.size == 0:
                    print(f"No open restaurants for day {day_label}.")
                    continue
                
                if t < self.T and t == 1:
                    indices = np.where(route.days == day_label)[0]
                    if indices.size == 0:
                        print(f"No node for day {day_label} in route.")
                        continue
                    restaurant_insertion_pos = indices[0] + 1
                elif t > 1:
                    indices = np.where(route.days == day_label)[0]
                    if indices.size == 0:
                        print(f"No node for day {day_label} in route.")
                        continue
                    restaurant_insertion_pos = indices[0]
                else:
                    restaurant_insertion_pos = len(route.nodes) - 1
                
                feas_mask_rest = vectorized_feasible_restaurant(route, open_restaurants, day_label, 
                                                               restaurant_insertion_pos, self.problem_data)
                feasible_restaurants = open_restaurants[feas_mask_rest]
                if feasible_restaurants.size == 0:
                    print(f"No feasible restaurant for day {day_label}.")
                    continue
                
                rand_idx = np.random.randint(feasible_restaurants.size)
                best_restaurant = feasible_restaurants[rand_idx]
                route.unvisited_restaurants = np.setdiff1d(route.unvisited_restaurants, best_restaurant)
                route.nodes = np.insert(route.nodes, restaurant_insertion_pos, best_restaurant)
                route.days = np.insert(route.days, restaurant_insertion_pos, day_label)
                route.order = np.arange(len(route.nodes))
                route.update_schedule(self.problem_data)
            
            self.route = route
            
            self.route.visited_hotels = [n for n in self.route.nodes if n not in ['0'] + list(self.problem_data.attraction_ids) + list(self.problem_data.restaurant_ids)]
            
            self.route.visited_restaurants = [n for n in self.route.nodes if n not in ['0'] + list(self.problem_data.attraction_ids) + list(self.problem_data.hotel_ids)]


            return self.route
        else:
            raise ValueError(f"Unknown initialization method: {method}")
               
    def solve(self, method=None, **kwargs):
        """
        Placeholder for future optimization heuristics.
        :param method: Optimization method name (optional).
        :param kwargs: Additional arguments for the method.
        :return: Current Route object (unmodified for now).
        """
        if self.route is None:
            raise ValueError("Route not initialized. Call initialize first.")
        elif method is None:
            raise ValueError(f"Optimization method '{method}' not implemented yet. Provide a method")
        elif method == "best_insertion":
            return self.best_insertion()
        else:
            raise ValueError(f"Optimization method '{method}' not implemented yet.")
                
    def best_insertion(self, list_size = 1):
        if self.route is None:
            raise ValueError("Route not initialized. Call initialize first.")
        
        while len(self.route.unvisited_attractions) > 0:

            attr_indices = np.arange(len(self.route.unvisited_attractions))
            pos_indices = np.arange(1, len(self.route.nodes))
            attr_grid, pos_grid = np.meshgrid(attr_indices, pos_indices, indexing='ij')
            attr_flat = attr_grid.ravel()
            pos_flat = pos_grid.ravel()
            attractions = self.route.unvisited_attractions[attr_flat]

            prev_nodes = self.route.nodes[pos_flat - 1]
            next_nodes = self.route.nodes[pos_flat]
            attr_node_indices = np.array([self.problem_data.node_to_index[a] for a in attractions])
            prev_node_indices = np.array([self.problem_data.node_to_index[n] for n in prev_nodes])
            next_node_indices = np.array([self.problem_data.node_to_index[n] for n in next_nodes])
        
            # Prize for inserted nodes
            base_prize_inserted = self.problem_data.p[attr_node_indices]  # Shape: (n_combinations,)
            order_prize_inserted = self.problem_data.pk[pos_flat, attr_node_indices]  # Shape: (n_combinations,)
            prize_inserted = base_prize_inserted + order_prize_inserted
            
            node_indices = np.arange(len(self.route.nodes))  # Positions in route
            node_to_indices = np.array([self.problem_data.node_to_index[n] for n in self.route.nodes])  # Node indices
            
            prize_change_shifted = np.zeros_like(attr_flat, dtype=float)
            affected_mask = np.arange(len(self.route.nodes))[None, :] >= pos_flat[:, None]
            original_prizes = self.problem_data.pk[node_indices, node_to_indices]  # Shape: (n_nodes,)

            new_positions = node_indices + 1
            new_prizes = np.zeros_like(original_prizes)
            valid_pos_mask = new_positions < self.problem_data.pk.shape[0]
            new_prizes[valid_pos_mask] = self.problem_data.pk[new_positions[valid_pos_mask], node_to_indices[valid_pos_mask]]
            
            prize_diff = new_prizes - original_prizes  # Shape: (n_nodes,)
            prize_change_shifted = np.sum(prize_diff * affected_mask, axis=1)  # Shape: (n_combinations,)
            total_prizes = prize_inserted + prize_change_shifted

            cost_to = self.problem_data.c[prev_node_indices, attr_node_indices]
            cost_from = self.problem_data.c[attr_node_indices, next_node_indices]
            cost_original = self.problem_data.c[prev_node_indices, next_node_indices]
            added_costs = cost_to + cost_from - cost_original
            
            service_times_i = self.problem_data.d[prev_node_indices]
            service_times_u = self.problem_data.d[attr_node_indices]
            travel_to = self.problem_data.e[prev_node_indices, attr_node_indices]
            travel_from = self.problem_data.e[attr_node_indices, next_node_indices]

            beg_i = self.route.visiting_times[pos_flat - 1]
            old_beg_j = self.route.visiting_times[pos_flat]
            days = self.route.days[pos_flat]
            early_u = np.array([self.problem_data.get_early_time(days[i], attractions[i]) for i in range(len(attractions))])
            beg_u = np.maximum(beg_i + service_times_i + travel_to, early_u)
            early_j = np.array([self.problem_data.get_early_time(days[i], next_nodes[i]) for i in range(len(next_nodes))])
            beg_j = np.maximum(beg_u + service_times_u + travel_from, early_j)
            added_times = np.maximum(beg_j - old_beg_j, 0)

            c1 = self.prize_weight*total_prizes - self.time_weight*added_costs - self.cost_weight*added_times

            sorted_indices = np.argsort(c1)[::-1]
            sorted_c1 = c1[sorted_indices]
            sorted_attractions = attractions[sorted_indices]
            sorted_positions = pos_flat[sorted_indices]
            sorted_beg_u = beg_u[sorted_indices]
            sorted_beg_j = beg_j[sorted_indices]
            sorted_added_times = added_times[sorted_indices]
            sorted_service_times_u = service_times_u[sorted_indices]
            sorted_travel_from = travel_from[sorted_indices]
            sorted_early_j = early_j[sorted_indices]

            feasible_found = False
            count = 0
            i = 0
            insertions_size = len(sorted_attractions)
            while i < insertions_size:
                pos = sorted_positions[i]
                if not self.route.is_feasible_insertion(self.problem_data, sorted_attractions[i], pos):
                    sorted_indices = np.delete(sorted_indices, i)
                    sorted_c1 = np.delete(sorted_c1, i)
                    sorted_attractions = np.delete(sorted_attractions, i)
                    sorted_positions = np.delete(sorted_positions, i)
                    sorted_beg_u = np.delete(sorted_beg_u, i)
                    sorted_beg_j = np.delete(sorted_beg_j, i)
                    sorted_added_times = np.delete(sorted_added_times, i)
                    sorted_service_times_u = np.delete(sorted_service_times_u, i)
                    sorted_travel_from = np.delete(sorted_travel_from, i)
                    sorted_early_j = np.delete(sorted_early_j, i)
                    insertions_size = len(sorted_attractions)
                else:
                    count += 1
                    i += 1
                    if count == list_size:
                        break
            
            if count == 0:
                break
            
            selected_index = 0 if list_size == 1 else np.random.randint(0, min(list_size, count-1))

            pos = sorted_positions[selected_index]  
            self.route.nodes = np.insert(self.route.nodes, pos, sorted_attractions[selected_index])
            self.route.days = np.insert(self.route.days, pos, self.route.days[pos])
            self.route.visiting_times = np.insert(self.route.visiting_times, pos, sorted_beg_u[selected_index])
            self.route.visiting_times[pos + 1] = sorted_beg_j[selected_index]

            # Update slacks
            self.route.slack_windows = np.insert(
                self.route.slack_windows, pos, 
                self.problem_data.get_late_time(self.route.days[pos], sorted_attractions[selected_index]) - sorted_beg_u[selected_index])
                
            self.route.slack_windows[pos + 1] = (
                self.problem_data.get_late_time(self.route.days[pos + 1], self.route.nodes[pos + 1]) 
                - sorted_beg_j[selected_index])

            prev_node_idx = self.problem_data.node_to_index[self.route.nodes[pos-1]]
            u_idx = self.problem_data.node_to_index[sorted_attractions[selected_index]]
            required_arrival = (
                self.route.visiting_times[pos-1] 
                + self.problem_data.d[prev_node_idx]  # Service time at i
                + self.problem_data.e[prev_node_idx, u_idx])
            early_u = self.problem_data.get_early_time(self.route.days[pos], sorted_attractions[selected_index])
            self.route.slack_forward[pos - 1] = max(0, early_u - required_arrival) 

            # Insert new forward slack (u -> j) with max(0, ...)
            self.route.slack_forward = np.insert(
                self.route.slack_forward, pos, 
                max(0, sorted_early_j[selected_index] - (sorted_beg_u[selected_index] + sorted_service_times_u[selected_index] + sorted_travel_from[selected_index])))

            # Propagate delay
            for k in range(pos + 1, len(self.route.nodes)):
                old_time = self.route.visiting_times[k]
                new_time = max(old_time, self.route.visiting_times[k-1] + self.problem_data.d[self.problem_data.node_to_index[self.route.nodes[k-1]]] + 
                            self.problem_data.e[self.problem_data.node_to_index[self.route.nodes[k-1]], self.problem_data.node_to_index[self.route.nodes[k]]])
                self.route.visiting_times[k] = new_time
                self.route.slack_windows[k] = self.problem_data.get_late_time(self.route.days[k], self.route.nodes[k]) - new_time
                if k < len(self.route.nodes) - 1:
                    next_idx = self.problem_data.node_to_index[self.route.nodes[k + 1]]
                    self.route.slack_forward[k] = max(0, (  # Ensure non-negative
                            self.problem_data.get_early_time(self.route.days[k+1], self.route.nodes[k+1]) 
                            - (new_time 
                            + self.problem_data.d[self.problem_data.node_to_index[self.route.nodes[k]]] 
                            + self.problem_data.e[self.problem_data.node_to_index[self.route.nodes[k]], next_idx]))) 

            self.route.unvisited_attractions = np.setdiff1d(self.route.unvisited_attractions, [sorted_attractions[selected_index]])
            feasible_found = True

            if not feasible_found:
                break
            if sorted_c1[0] < 0:
                break

        self.route.visited_attractions = [n for n in self.route.nodes if n not in ['0'] + list(self.problem_data.hotel_ids) + list(self.problem_data.restaurant_ids)]
        return self.route