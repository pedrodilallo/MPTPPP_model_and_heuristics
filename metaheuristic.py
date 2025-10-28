import time
import numpy as np
from heuristic import Heuristic
from local_search import LocalSearch
from route import Route

class Metaheuristic:
    def __init__(self, problem_data, T: int, **params):
        self.problem_data = problem_data
        self.T = T
        self.params = params  
        self.best_solution = None
        self.best_profit = -np.inf
        self.iterations = 0
        self.time = None

    def solve(self,method): 

        if method is None:
            raise ValueError(f"Optimization method '{method}' not implemented yet. Provide a method. Current Methods: grasp")
        elif method == "grasp":
            return self.grasp()
        elif method == "tabu":
            return self.best_insertion_adaptative()
        else:
            raise ValueError(f"Optimization method '{method}' not implemented yet.")
        
    def grasp(self):
        """GRASP: Randomized construction + local search."""
        self.time = time.time()
        for iterations in range(self.params.get("grasp_iterations", 10) + 1):

            heuristic = Heuristic(self.problem_data, self.T, cost_weight=self.params.get('cost_weight',1.0), time_weight=self.params.get('time_weight',1.0),prize_weight=self.params.get('prize_weight',1.0))
            initial_route = heuristic.initialize_feasable(method="farthest_hotel")
            constructed_route = heuristic.solve(
                method="best_insertion",
                list_size=self.params.get("grasp_candidate_size", 3)
            )
            
            local_search = LocalSearch(constructed_route, self.problem_data)
            improved_route = local_search.solve()
            self.iterations += local_search.iterations
            
            profit = improved_route.get_total_prizes(self.problem_data) - improved_route.get_total_costs(self.problem_data)
            if profit > self.best_profit:
                self.best_profit = profit
                self.best_solution = improved_route

        self.time = round(time.time() - self.time,6)

        return self.best_solution
        
