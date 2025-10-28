import numpy as np
from route import Route
import neighborhood as nb

class Tabu:
    def __init__(self, route, problem_data, debug: bool = False,**params):
        self.route = route
        self.problem_data = problem_data
        self.best_profit = self.route.get_total_prizes(self.problem_data) - self.route.get_total_costs(self.problem_data)
        self.debug = debug
        self.params = params
        self.tabu_matrix = np.zeros_like(problem_data.c)
        self.tabu_tenure = params.get('tabu_tenure',(problem_data.n_nodes)/2)  
        self.itx = params.get('itx',problem_data.n_nodes/2)



    def classify_candidates(self,neighborhoods): 
        candidates = []
        
        for nb_type, nb in neighborhoods.items():   
            for nb_numb in range(len(nb.sorted_gain)): # for the index of each neighbour from a neighborhood type
                profit = round(self.best_profit + nb.sorted_gain[0],2)
                move_data = {
                    'type': nb_type,
                    'profit': self.best_profit + nb.sorted_gain[nb_numb].round(2),
                    'gain': nb.sorted_gain[nb_numb].round(2),
                    'tabu_status': None,
                    'params': None
                }

                if nb_type == 'addition':
                    move_data['params'] = (
                        nb.sorted_attractions[nb_numb],
                        nb.sorted_positions[nb_numb],

                    )
                    move_data['action_data'] = (nb.sorted_attractions[nb_numb], nb.sorted_positions[nb_numb])
                    
                    prev_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_positions[nb_numb] -1]]
                    next_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_positions[nb_numb]]]
                    node_idx = self.problem_data.node_to_index[nb.sorted_attractions[nb_numb]]

                    move_data['tabu_status'] = sum(i > self.tabu_tenure for i in [self.tabu_matrix[prev_idx][next_idx],self.tabu_matrix[prev_idx][node_idx],self.tabu_matrix[node_idx][next_idx]])
        
                    if move_data['tabu_status'] == 1: move_data['tabu_status'] = True
                    
                    move_data['tabu_age'] = max([self.tabu_matrix[prev_idx][next_idx],self.tabu_matrix[prev_idx][node_idx],self.tabu_matrix[node_idx][next_idx]])        

                    candidates.append(move_data)

                elif nb_type == 'removal':
                    move_data['params'] = (
                        nb.sorted_attractions[nb_numb],
                        nb.sorted_positions[nb_numb],
                        nb.sorted_beg_j[nb_numb],
                        nb.sorted_reduced_times[nb_numb]
                    )
                    move_data['action_data'] = (nb.sorted_attractions[nb_numb], nb.sorted_positions[nb_numb])

                    prev_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_positions[nb_numb] -1]]
                    next_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_positions[nb_numb]+1]]
                    node_idx = self.problem_data.node_to_index[nb.sorted_attractions[nb_numb]]

                    move_data['tabu_status'] = sum(i > self.tabu_tenure for i in [self.tabu_matrix[prev_idx][next_idx],self.tabu_matrix[prev_idx][node_idx],self.tabu_matrix[node_idx][next_idx]])

                    if move_data['tabu_status'] == 1: move_data['tabu_status'] = True

                    move_data['tabu_age'] = max([self.tabu_matrix[prev_idx][next_idx],self.tabu_matrix[prev_idx][node_idx],self.tabu_matrix[node_idx][next_idx]])
                    
                    candidates.append(move_data)
            
                elif nb_type == 'swap':
                    move_data['params'] = (
                        nb.sorted_position_k[nb_numb],
                        nb.sorted_position_m[nb_numb],
                        nb.sorted_new_beginning_time_at_k[nb_numb],
                        nb.sorted_new_beginning_time_at_m[nb_numb],
                        nb.sorted_added_times[nb_numb],
                        nb.sorted_service_times_at_k[nb_numb],
                        nb.sorted_service_times_at_m[nb_numb],
                        nb.sorted_travel_from_k_to_successor[nb_numb],
                        nb.sorted_travel_from_m_to_successor[nb_numb],
                        nb.sorted_early_time_at_m[nb_numb]
                    )
                    move_data['action_data'] = (nb.sorted_position_k[nb_numb], nb.sorted_position_m[nb_numb])

                    k_prev_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb] -1]]
                    k_next_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]+1]]
                    m_prev_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_m[nb_numb] -1]]
                    m_next_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_m[nb_numb]+1]]
                    new_node_k_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]]]
                    old_node_m_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_m[nb_numb]]]

                    modified_arcs = [self.tabu_matrix[k_prev_idx][new_node_k_idx],self.tabu_matrix[m_prev_idx][new_node_k_idx],self.tabu_matrix[new_node_k_idx][k_next_idx],self.tabu_matrix[new_node_k_idx][m_next_idx],self.tabu_matrix[m_prev_idx][old_node_m_idx],self.tabu_matrix[k_prev_idx][old_node_m_idx],self.tabu_matrix[old_node_m_idx][m_next_idx],self.tabu_matrix[old_node_m_idx][k_next_idx]]

                    move_data['tabu_status'] = sum(i > self.tabu_tenure for i in modified_arcs)

                    if move_data['tabu_status'] <= 4: move_data['tabu_status'] = True
                    move_data['tabu_age'] = max(modified_arcs)

                    candidates.append(move_data)
                
                elif nb_type == 'insertion':
                    move_data['params'] = (
                        nb.sorted_position_k[nb_numb],
                        nb.sorted_new_position_k[nb_numb],
                        nb.sorted_new_beginning_time_at_k[nb_numb],
                        nb.sorted_added_times[nb_numb],
                        nb.sorted_service_times_at_k[nb_numb],
                        nb.sorted_travel_from_k_to_successor[nb_numb],
                        nb.sorted_early_time_at_next[nb_numb]
                    )

                    move_data['action_data'] = (nb.sorted_position_k[nb_numb], nb.sorted_new_position_k[nb_numb],)

                    old_prev_node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb] - 1]]
                    old_next_node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]+1]]
                    new_prev_node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_new_position_k[nb_numb]-1]]
                    new_next_node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_new_position_k[nb_numb]]]
                    node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]]]

                    modified_arcs = [self.tabu_matrix[old_prev_node_idx][node_idx],self.tabu_matrix[old_prev_node_idx][old_next_node_idx],self.tabu_matrix[new_prev_node_idx][node_idx],self.tabu_matrix[node_idx][new_next_node_idx],self.tabu_matrix[new_prev_node_idx][new_next_node_idx],self.tabu_matrix[node_idx][old_next_node_idx]]
                    move_data['tabu_status'] = sum(i > self.tabu_tenure for i in modified_arcs)

                    if move_data['tabu_status'] <= 3: move_data['tabu_status'] = True
                    move_data['tabu_age'] = max(modified_arcs)

                    candidates.append(move_data)

                elif nb_type == 'replace':
                    move_data['params'] = (
                        nb.sorted_position_k[nb_numb],
                        nb.sorted_new_node[nb_numb],
                        nb.sorted_new_beginning_time_at_k[nb_numb],
                        nb.sorted_added_times[nb_numb],
                        nb.sorted_service_times_at_k[nb_numb],
                        nb.sorted_travel_from_k_to_successor[nb_numb],
                        nb.sorted_early_time_at_k[nb_numb]
                    )
                    move_data['action_data'] = (nb.sorted_position_k[nb_numb], nb.sorted_new_node[nb_numb])

                    prev_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb] -1]]
                    next_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]+1]]
                    new_node_idx = self.problem_data.node_to_index[nb.sorted_new_node[nb_numb]]
                    old_node_idx = self.problem_data.node_to_index[self.route.nodes[nb.sorted_position_k[nb_numb]]]
                    
                    move_data['tabu_status'] = sum(i > self.tabu_tenure for i in [self.tabu_matrix[prev_idx][old_node_idx],self.tabu_matrix[next_idx][old_node_idx],self.tabu_matrix[new_node_idx][next_idx],self.tabu_matrix[prev_idx][new_node_idx]])

                    if move_data['tabu_status'] <= 2: move_data['tabu_status'] = True
                    move_data['tabu_age'] = max([self.tabu_matrix[prev_idx][old_node_idx],self.tabu_matrix[next_idx][old_node_idx],self.tabu_matrix[new_node_idx][next_idx],self.tabu_matrix[prev_idx][new_node_idx]])

                    candidates.append(move_data)

        return candidates
    
    def solve(self):
        improved = True
        it = 0
        while it < self.itx: # this loop should check for the max_TimeBT (parameter inside **params set to 30s default)and it should keep running until the time is reached. 

            improved = False
            best_neighbor = None
            best_profit = self.best_profit
            best_action = None  # Tuple of (neighborhood_type, move_data)

            # Generate all neighborhoods simultaneously
            neighborhoods = {
                'addition': self.route.generate_additions(self.problem_data),
                'removal': self.route.generate_removals(self.problem_data),
                'swap': self.route.generate_swaps(self.problem_data),
                'insertion': self.route.generate_insertions(self.problem_data),
                'replace': self.route.generate_replaces(self.problem_data)}

            candidates = self.classify_candidates(neighborhoods)

            if not candidates:
                if self.debug:
                    print("No More Fesable Candidates Available")
                break

            best_candidate = max(candidates, key=lambda x: x['profit'])            
            if best_candidate['profit'] < best_profit: # This needs to leave and in its place there should be a check for non-tabu candidates
                # Check for the first non tabu movement and select it
                try: 
                    best_candidate = max((c for c in candidates if c['tabu_status'] == False), key=lambda x: x['profit'])                
                except: 

                    # If none are non tabu, select the movement with the least tabu status according to the tabu matrix (smallest number of itx)
                    try:
                        best_candidate = min((c for c in candidates if c['tabu_status'] == True), key=lambda x: x['tabu_age'])                
                    except: break

            best_profit = best_candidate['profit']
            best_action = (best_candidate['type'], best_candidate['action_data'])

            # Apply the corresponding move and register its reverse as tabu for itx iterarions
            if best_candidate['type'] == 'addition':
                best_neighbor = self._apply_addition(*best_candidate['params'])
            
            elif best_candidate['type'] == 'removal':
                best_neighbor = self._apply_removal(*best_candidate['params'])
            
            elif best_candidate['type'] == 'swap':                
                best_neighbor = self._apply_swap(*best_candidate['params'])
            
            elif best_candidate['type'] == 'insertion':
                best_neighbor = self._apply_insertion(*best_candidate['params'])
            
            elif best_candidate['type'] == 'replace':
                best_neighbor = self._apply_replace(*best_candidate['params'])
                       
            if np.any(best_neighbor.slack_windows < 0): 
                self.route.print_route()
                print(best_candidate)
                print("="*75)
                best_neighbor.print_route()
                raise Exception("ERROR GENERATING ROUTE")

            profit = best_neighbor.get_total_prizes(self.problem_data) - best_neighbor.get_total_costs(self.problem_data)
            # Apply the best move if found
            if  profit > best_profit:
                self.route = best_neighbor
                self.best_profit = best_profit

            # Update visited/unvisited sets
            self.route.visited_attractions = np.array([n for n in self.route.nodes if n in self.problem_data.attraction_ids])
            self.route.visited_restaurants = np.array([n for n in self.route.nodes if n in self.problem_data.restaurant_ids])
            self.route.visited_hotels = np.array([n for n in self.route.nodes if n in self.problem_data.hotel_ids])
            self.route.unvisited_attractions = np.setdiff1d(self.problem_data.attraction_ids, self.route.visited_attractions)
            self.route.unvisited_restaurants = np.setdiff1d(self.problem_data.restaurant_ids, self.route.visited_restaurants)
            self.route.unvisited_hotels = np.setdiff1d(self.problem_data.hotel_ids, self.route.visited_hotels)
            
            it += 1
        # when time run out, return the best route
        return self.route

    def _apply_addition(self, attraction, pos):
        """
        Apply an addition move by inserting an attraction at the specified position, mirroring
        the constructive heuristic's insertion logic.

        Args:
            attraction: Node ID to insert.
            pos: Position index to insert the attraction.
            beg_u: Visiting time at the inserted node.
            beg_j: New visiting time at the next node.
            added_time: Additional time caused by insertion.
            service_time_u: Service time at the inserted node.
            travel_from: Travel time from inserted node to next node.
            early_j: Early time at the next node.

        Returns:
            Route: New route with the addition applied.
        """

        prev_idx = self.problem_data.node_to_index[self.route.nodes[pos -1]]
        next_idx = self.problem_data.node_to_index[self.route.nodes[pos]]
        node_idx = self.problem_data.node_to_index[attraction]
    
        # add a number of iterations
        self.tabu_matrix[prev_idx][next_idx] += self.itx
        self.tabu_matrix[prev_idx][node_idx] += self.itx
        self.tabu_matrix[node_idx][next_idx] += self.itx
        

        # Insert the attraction at the specified position
        new_nodes = np.insert(self.route.nodes, pos, attraction)
        new_days = np.insert(self.route.days, pos, self.route.days[pos])

        new_visited_attractions = np.append(self.route.visited_attractions, attraction)
        new_unvisited_attractions = np.setdiff1d(self.route.unvisited_attractions, [attraction])

        new_route = Route(
            nodes=new_nodes,
            days=new_days,
            attractions=new_unvisited_attractions,
            restaurants=self.route.unvisited_restaurants,
            hotels=self.route.unvisited_hotels,
            visiting_times=np.zeros_like(new_nodes,dtype='int64'),
            slack_windows=np.zeros_like(new_nodes,dtype='int64')
        )
        new_route.update_schedule(self.problem_data)
        
        new_route.order = np.arange(len(new_nodes))
        new_route.visited_attractions = new_visited_attractions
        new_route.visited_restaurants = self.route.visited_restaurants
        new_route.visited_hotels = self.route.visited_hotels

        return new_route

    def _apply_removal(self, attraction, pos, beg_j, reduced_time):
        """
        Apply a removal move by deleting an attraction at the specified position.

        Args:
            attraction: Node ID to remove.
            pos: Position index of the node to remove.
            beg_j: New visiting time at the next node (used as a reference).
            reduced_time: Time saved by removal.

        Returns:
            Route: New route with the removal applied.
        """
        prev_idx = self.problem_data.node_to_index[self.route.nodes[pos -1]]
        next_idx = self.problem_data.node_to_index[self.route.nodes[pos+1]]
        node_idx = self.problem_data.node_to_index[attraction]

        ## add a number of fixed iterations
        self.tabu_matrix[prev_idx][next_idx] += self.itx
        self.tabu_matrix[prev_idx][node_idx] += self.itx
        self.tabu_matrix[node_idx][next_idx] += self.itx

        # Remove the node at position pos
        new_nodes = np.delete(self.route.nodes, pos)
        new_days = np.delete(self.route.days, pos)
        new_visiting_times = np.delete(self.route.visiting_times, pos)
        new_slack_windows = np.delete(self.route.slack_windows, pos)
        new_slack_forward = np.delete(self.route.slack_forward, pos)

        
        prev_idx = self.problem_data.node_to_index[new_nodes[pos - 1]]

        for k in range(max(1, pos), len(new_nodes)):

            from_idx = self.problem_data.node_to_index[new_nodes[k - 1]]
            current_time = new_visiting_times[k - 1] + self.problem_data.d[from_idx]

            to_idx = self.problem_data.node_to_index[new_nodes[k]]
            arrival_time = current_time + self.problem_data.e[from_idx, to_idx]

            early_time = self.problem_data.get_early_time(new_days[k], new_nodes[k])
            new_visiting_times[k] = max(arrival_time, early_time)
            late_time = self.problem_data.get_late_time(new_days[k], new_nodes[k])
            new_slack_windows[k] = late_time - new_visiting_times[k]
            
            if k < len(new_nodes) - 1:
                next_idx = self.problem_data.node_to_index[new_nodes[k + 1]]
                service_time = self.problem_data.d[to_idx]
                travel_time = self.problem_data.e[to_idx, next_idx]
                new_slack_forward[k] = max(0,
                                        self.problem_data.get_early_time(new_days[k + 1], new_nodes[k + 1]) -
                                        (new_visiting_times[k] + service_time + travel_time))

        
        new_visited_attractions = np.setdiff1d(self.route.visited_attractions, [attraction])
        new_unvisited_attractions = np.append(self.route.unvisited_attractions, attraction)
        
        new_route = Route(
            nodes=new_nodes,
            days=new_days,
            attractions=new_unvisited_attractions,  
            restaurants=self.route.unvisited_restaurants,
            hotels=self.route.unvisited_hotels,
            visiting_times=new_visiting_times,
            slack_windows=new_slack_windows)
                
        new_route.slack_forward = new_slack_forward
        new_route.order = np.arange(len(new_nodes))
        new_route.visited_attractions = new_visited_attractions
        new_route.visited_restaurants = self.route.visited_restaurants
        new_route.visited_hotels = self.route.visited_hotels
    
        return new_route


    def _apply_swap(self, pos_k, pos_m, beg_k, beg_m, added_times, service_k, service_m, travel_k, travel_m, early_m):
        """
        Apply a swap move by exchanging nodes at positions k and m.

        Args:
            pos_k: Position of first node.
            pos_m: Position of second node.
            beg_k: New visiting time at position k.
            beg_m: New visiting time at position m.
            added_times: Array of [k_change, m_change].
            service_k: Service time at new node at k.
            service_m: Service time at new node at m.
            travel_k: Travel time from new node at k to successor.
            travel_m: Travel time from new node at m to successor.
            early_m: Early time at new node at m.

        Returns:
            Route: New route with the swap applied.
        """
        k_prev_idx = self.problem_data.node_to_index[self.route.nodes[pos_k -1]]
        k_next_idx = self.problem_data.node_to_index[self.route.nodes[pos_k+1]]
        m_prev_idx = self.problem_data.node_to_index[self.route.nodes[pos_m -1]]
        m_next_idx = self.problem_data.node_to_index[self.route.nodes[pos_m+1]]
        new_node_k_idx = self.problem_data.node_to_index[self.route.nodes[pos_k]]
        old_node_m_idx = self.problem_data.node_to_index[self.route.nodes[pos_m]]

        self.tabu_matrix[k_prev_idx][new_node_k_idx] += self.itx
        self.tabu_matrix[m_prev_idx][new_node_k_idx] += self.itx
        self.tabu_matrix[new_node_k_idx][k_next_idx] += self.itx
        self.tabu_matrix[new_node_k_idx][m_next_idx] += self.itx
        self.tabu_matrix[m_prev_idx][old_node_m_idx] += self.itx
        self.tabu_matrix[k_prev_idx][old_node_m_idx] += self.itx
        self.tabu_matrix[old_node_m_idx][m_next_idx] += self.itx
        self.tabu_matrix[old_node_m_idx][k_next_idx] += self.itx


        new_nodes = self.route.nodes.copy()
        new_days = self.route.days.copy()

        new_nodes[pos_k], new_nodes[pos_m] = new_nodes[pos_m], new_nodes[pos_k]

        new_route = Route(
            nodes=new_nodes,
            days=new_days,
            attractions=self.route.unvisited_attractions,
            restaurants=self.route.unvisited_restaurants,
            hotels=self.route.unvisited_hotels,
            visiting_times=None,
            slack_windows=None)
        
        
        new_route.update_schedule(self.problem_data)
        new_route.order = np.arange(len(new_nodes))
        new_route.visited_attractions = self.route.visited_attractions
        new_route.visited_restaurants = self.route.visited_restaurants
        new_route.visited_hotels = self.route.visited_hotels

        return new_route


    def _apply_insertion(self, pos_k, new_pos_k, beg_k, added_time, service_k, travel_k, early_next):
        """
        Apply an insertion move by relocating a node from pos_k to new_pos_k.

        Args:
            pos_k: Original position of the node.
            new_pos_k: New position for the node.
            beg_k: New visiting time at new_pos_k.
            added_time: Additional time caused by insertion.
            service_k: Service time at the node.
            travel_k: Travel time from node to successor.
            early_next: Early time at the successor node.

        Returns:
            Route: New route with the insertion applied.
        """
        old_prev_node_idx = self.problem_data.node_to_index[self.route.nodes[pos_k - 1]]
        old_next_node_idx = self.problem_data.node_to_index[self.route.nodes[pos_k+1]]
        new_prev_node_idx = self.problem_data.node_to_index[self.route.nodes[new_pos_k-1]]
        new_next_node_idx = self.problem_data.node_to_index[self.route.nodes[new_pos_k]]
        node_idx = self.problem_data.node_to_index[self.route.nodes[pos_k]]

        self.tabu_matrix[old_prev_node_idx][node_idx] += self.itx
        self.tabu_matrix[old_prev_node_idx][old_next_node_idx] += self.itx
        self.tabu_matrix[new_prev_node_idx][node_idx] += self.itx
        self.tabu_matrix[node_idx][new_next_node_idx] += self.itx
        self.tabu_matrix[new_prev_node_idx][new_next_node_idx] += self.itx
        self.tabu_matrix[node_idx][old_next_node_idx] += self.itx

        if pos_k < new_pos_k:
            new_nodes = np.concatenate([self.route.nodes[:pos_k], self.route.nodes[pos_k+1:new_pos_k+1],
                                    [self.route.nodes[pos_k]], self.route.nodes[new_pos_k+1:]])
            
            new_days = np.concatenate([self.route.days[:pos_k], self.route.days[pos_k+1:new_pos_k+1],
                                    [self.route.days[new_pos_k+1]], self.route.days[new_pos_k+1:]])
            
        else:
            new_nodes = np.concatenate([self.route.nodes[:new_pos_k], [self.route.nodes[pos_k]],
                                    self.route.nodes[new_pos_k:pos_k], self.route.nodes[pos_k+1:]])
            
            new_days = np.concatenate([self.route.days[:new_pos_k], [self.route.days[new_pos_k+1]],
                                    self.route.days[new_pos_k:pos_k], self.route.days[pos_k+1:]])

        new_route = Route(
            nodes=new_nodes,
            days=new_days,
            attractions=self.route.unvisited_attractions,
            restaurants=self.route.unvisited_restaurants,
            hotels=self.route.unvisited_hotels,
            visiting_times=None,
            slack_windows=None
        )

        new_route.update_schedule(self.problem_data)
        new_route.visited_attractions = self.route.visited_attractions
        new_route.visited_restaurants = self.route.visited_restaurants
        new_route.visited_hotels = self.route.visited_hotels
        return new_route


    def _apply_replace(self, pos_k, new_node, beg_k, added_time, service_k, travel_k, early_k):
        """
        Apply a replace move by replacing a node at pos_k with new_node.

        Args:
            pos_k: Position of the node to replace.
            new_node: New node ID to insert.
            beg_k: New visiting time at pos_k.
            added_time: Additional time caused by replacement.
            service_k: Service time at new_node.
            travel_k: Travel time from new_node to successor.
            early_k: Early time at new_node.

        Returns:
            Route: New route with the replacement applied.
        """

        prev_idx = self.problem_data.node_to_index[self.route.nodes[pos_k -1]]
        next_idx = self.problem_data.node_to_index[self.route.nodes[pos_k+1]]
        new_node_idx = self.problem_data.node_to_index[new_node]
        old_node_idx = self.problem_data.node_to_index[self.route.nodes[pos_k]]
        
        self.tabu_matrix[prev_idx][old_node_idx] += self.itx
        self.tabu_matrix[next_idx][old_node_idx] += self.itx
        self.tabu_matrix[new_node_idx][next_idx] += self.itx
        self.tabu_matrix[prev_idx][new_node_idx] += self.itx

        old_node = self.route.nodes[pos_k]
        new_nodes = self.route.nodes.copy()
        new_nodes[pos_k] = new_node

        # Determine node type
        old_node = self.route.nodes[pos_k]
        new_nodes = self.route.nodes.copy()
        new_nodes[pos_k] = new_node

        # Determine node type
        if old_node in self.route.visited_attractions:
            node_type = 'attraction'
            new_visited_attractions = np.setdiff1d(self.route.visited_attractions, [old_node])
            new_visited_attractions = np.append(new_visited_attractions, new_node)
            new_unvisited_attractions = np.setdiff1d(self.route.unvisited_attractions, [new_node])
            new_unvisited_attractions = np.append(new_unvisited_attractions, old_node)
            new_visited_restaurants = self.route.visited_restaurants
            new_visited_hotels = self.route.visited_hotels
            new_unvisited_restaurants = self.route.unvisited_restaurants
            new_unvisited_hotels = self.route.unvisited_hotels
        elif old_node in self.route.visited_restaurants:
            node_type = 'restaurant'
            new_visited_restaurants = np.setdiff1d(self.route.visited_restaurants, [old_node])
            new_visited_restaurants = np.append(new_visited_restaurants, new_node)
            new_unvisited_restaurants = np.setdiff1d(self.route.unvisited_restaurants, [new_node])
            new_unvisited_restaurants = np.append(new_unvisited_restaurants, old_node)
            new_visited_attractions = self.route.visited_attractions
            new_visited_hotels = self.route.visited_hotels
            new_unvisited_attractions = self.route.unvisited_attractions
            new_unvisited_hotels = self.route.unvisited_hotels
        elif old_node in self.route.visited_hotels:
            node_type = 'hotel'
            new_visited_hotels = np.setdiff1d(self.route.visited_hotels, [old_node])
            new_visited_hotels = np.append(new_visited_hotels, new_node)
            new_unvisited_hotels = np.setdiff1d(self.route.unvisited_hotels, [new_node])
            new_unvisited_hotels = np.append(new_unvisited_hotels, old_node)
            new_visited_attractions = self.route.visited_attractions
            new_visited_restaurants = self.route.visited_restaurants
            new_unvisited_attractions = self.route.unvisited_attractions
            new_unvisited_restaurants = self.route.unvisited_restaurants
        else:
            raise ValueError(f"Node {old_node} is not a visited attraction, restaurant, or hotel.")

        new_route = Route(
            nodes=new_nodes,
            days=self.route.days,
            attractions=new_unvisited_attractions if node_type == 'attraction' else self.route.unvisited_attractions,
            restaurants=new_unvisited_restaurants if node_type == 'restaurant' else self.route.unvisited_restaurants,
            hotels=new_unvisited_hotels if node_type == 'hotel' else self.route.unvisited_hotels,
            visiting_times=None,
            slack_windows=None
        )
        new_route.update_schedule(self.problem_data)
        new_route.visited_attractions = new_visited_attractions
        new_route.visited_restaurants = new_visited_restaurants
        new_route.visited_hotels = new_visited_hotels
        return new_route