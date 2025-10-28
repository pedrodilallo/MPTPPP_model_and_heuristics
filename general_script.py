import random
import pandas as pd 
import numpy as np
import import_instances_for_heuristics as ih 
import time
import csv
import copy 
from route import Route
from heuristic import Heuristic
from route_builder import build_route_from_solution
from local_search import LocalSearch
from metaheuristic import Metaheuristic
from tabu import Tabu

def print_method_for_instance(problemdata,inst_type : int ,cls : str,distribution :str,T : str,n : str, method_name : str) -> int:
    print(f"\n {method_name.upper()}: ")
    inst_type = "" if inst_type == 1 else inst_type
    if method_name != "gurobi": 
        raise ValueError(f"Only implemented for gurobi, not {method_name}")
    
    optimal = build_route_from_solution(f'/home/dilsaria_suse/Documents/graduacao/IC-PO/Tourist_Routing_Problem/solutions{inst_type}/{cls}/{distribution}/{T}_days/{n}/{method_name}/variables.csv', problemdata)
    optimal.print_route()
    print(optimal.get_total_prizes(problemdata) - optimal.get_total_costs(problemdata))

class ProblemData:
    """
    Encapsulates the various matrices & vectors from get_instance_data_heurstics.
    Provides methods for easy lookups in cost, time, hotels, restaurants, etc.
    """
    def __init__(self,
                 c: pd.DataFrame,  
                 p: pd.DataFrame,  
                 pk: pd.DataFrame, 
                 d: pd.DataFrame,  
                 e: pd.DataFrame,  
                 a: pd.DataFrame,  
                 b: pd.DataFrame,  
                 R: pd.DataFrame,  
                 H: pd.DataFrame): 
        
        self.c_df = c
        self.p_df = p
        self.pk_df = pk
        self.d_df = d
        self.e_df = e
        self.a_df = a
        self.b_df = b
        self.R_df = R
        self.H_df = H

        self.node_labels = list(c.columns) 
        self.node_to_index = {label: idx for idx, label in enumerate(self.node_labels)}
        self.n_nodes = len(self.node_labels)

        # 3) Convert c and e to NumPy for faster lookups:
        self.c = c.values
        self.e = e.values

        # 4) Convert p, d to 1D arrays (if they are one-column DataFrames).
        #    shape: (n_nodes,)
        self.p = p.T.squeeze().values  # prize for each node
        self.d = d.T.squeeze().values  # service time for each node

        # 5) pk (prize_per_order): shape might be (n_orders x n_nodes)
        self.pk = pk.values  # or keep as DataFrame if you prefer

        # 6) Early/late times (a, b). Usually shape: day x node. 
        self.a = a.values
        self.b = b.values
        self.day_labels = list(a.index)
        self.day_to_index = {day_label: idx for idx, day_label in enumerate(self.day_labels)}
        self.n_days = len(self.day_labels)

        self.hotel_ids = self.H_df.index.to_numpy()   # Array of hotel IDs, e.g., ['18', '73', ...]
        self.hotel_flags = self.H_df.values             # 2D array of open flags: shape (n_hotels, n_days)
        self.day_labels = list(self.H_df.columns)
        self.day_to_index = {day: idx for idx, day in enumerate(self.day_labels)}

        self.restaurant_ids = self.R_df.index.to_numpy()   # Array of restaurant IDs, e.g., ['18', '73', ...]
        self.restaurant_flags = self.R_df.values             # 2D array of open flags: shape (n_restaurants, n_days)
        self.day_labels = list(self.R_df.columns)
        self.day_to_index = {day: idx for idx, day in enumerate(self.day_labels)}

        self.R = R.values
        self.H = H.values
        mandatory_nodes = set(["0"]).union(set(self.hotel_ids), set(self.restaurant_ids))
        self.attraction_ids = np.array(list(set(self.node_labels) - mandatory_nodes))      
        self.total_prize_df =  self.pk_df + self.p
        self.total_prize = self.p + self.pk  

    def get_cost(self, node_i, node_j):
        """ Distance from node_i to node_j """
        i_idx = self.node_to_index[node_i]
        j_idx = self.node_to_index[node_j]
        return self.c[i_idx, j_idx]

    def get_time(self, node_i, node_j):
        """ Travel time from node_i to node_j """
        i_idx = self.node_to_index[node_i]
        j_idx = self.node_to_index[node_j]
        return self.e[i_idx, j_idx]

    def get_prize(self, node_i):
        """ Prize for visiting node_i """
        i_idx = self.node_to_index[node_i]
        return self.p[i_idx]

    def get_service_time(self, node_i):
        """ Service time for node_i """
        i_idx = self.node_to_index[node_i]
        return self.d[i_idx]

    def get_prize_per_order(self, order_k, node_i):
        """
        If pk is shape (n_orders x n_nodes),
        order_k is the row, node_i is the column.
        """
        k_idx = int(order_k)  # or map if needed
        i_idx = self.node_to_index[node_i]
        return self.pk[k_idx, i_idx]

    def get_early_time(self, day_label, node_i):
        """ Early time for node_i on a specific day. """
        day_idx = self.day_to_index[day_label]
        node_idx = self.node_to_index[node_i]
        return self.a[day_idx, node_idx]

    def get_late_time(self, day_label, node_i):
        """ Late time for node_i on a specific day. """
        day_idx = self.day_to_index[day_label]
        node_idx = self.node_to_index[node_i]
        return self.b[day_idx, node_idx]

    def is_restaurant_open(self, restaurant_id, day_label):
        return int(self.R_df.loc[restaurant_id, day_label])


    def is_hotel_open(self, hotel_id, day_label):
        return int(self.H_df.loc[hotel_id, day_label])

    def get_open_restaurants(self, day_label):
        """
        Returns a tuple (restaurant_ids, early_times) for restaurants that are open on the given day.
        The early time for each restaurant is taken from self.a for that day.
        """
        day_idx = self.day_to_index[day_label]
        # Boolean array indicating which restaurants are open on that day.
        open_flags = self.restaurant_flags[:, day_idx] == 1
        open_ids = self.restaurant_ids[open_flags]
        # Look up the early time for each open restaurant.
        # We assume that self.node_to_index maps restaurant IDs to the correct column in self.a.
        open_early_times = np.array([self.a[day_idx, self.node_to_index[r]] for r in open_ids])
        return open_ids, open_early_times


    def get_open_hotels(self, day_label):
        """
        Returns a tuple (hotel_ids, early_times) for hotels that are open on the given day.
        The early time for each hotel is taken from self.a for that day.
        """
        day_idx = self.day_to_index[day_label]
        open_flags = self.hotel_flags[:, day_idx] == 1
        open_ids = self.hotel_ids[open_flags]
        open_early_times = np.array([self.a[day_idx, self.node_to_index[h]] for h in open_ids])
        return open_ids, open_early_times

def build_problem_data(inst_type, cls, distrib, n_days, n):
    (distance_matrix,
     prizes,
     prizes_per_order,
     Service_Times,
     time_matrix,
     early_times,
     late_times,
     restaurants_matrix,
     hotels_matrix) = ih.get_instance_data_heurstics(
         inst_type, cls, distrib, n_days, n
    )

    # Now instantiate the ProblemData class:
    problem_data = ProblemData(
        c=distance_matrix,
        p=prizes,
        pk=prizes_per_order,
        d=Service_Times,
        e=time_matrix,
        a=early_times,
        b=late_times,
        R=restaurants_matrix,
        H=hotels_matrix
    )
    return problem_data

def check_feasable(route,data):
    print("Time Check:")
    print(data.a_df)
    print(data.b_df)
    print(data.d_df)
    print(data.e_df)
    print("Prizes:")
    print(data.p_df)
    print(data.pk_df)
    print('costs:')
    print(data.c_df)
    
def main():
    
    with open(f"tabu_results_{time.strftime('%b-%d-%Y_%H%M_%S', time.localtime())}.csv", 'w', newline='') as csvfile:
        
        instance_names = [(cls,distribution,n_days,size) for cls in ['c1','r1','rc1'] for distribution in ['uniform'] for n_days in [2,4,7] for size in [10,20,30,40,50,60,70,80]]
        lb_weights = 0
        cw = 1
        tw = 1
        pw = 1
        grasp_iterations =  10
        itx = 600
        tabu_tenure = 10 
        
        fieldnames = [
            'type','class','distribution','n','T','cost_weight','time_weight','prize_weight','profit','time_taken','total_prize','total_cost','total_profit_tabu','total_profit_gurobi','termination_condition','tabu_tenure','itx']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        inst_type = 3
        tabu_tenure = 35
        itx = 600

        for cls,distribution,T,n in instance_names:
            equal = 0
            params = {'tabu_tenure': tabu_tenure, 'itx':itx}
            print("Type:",inst_type," cls:", cls," distrib:", distribution," T:", T," n:", n,'tabu_tenure', tabu_tenure, ' itx: ',itx)

            pd_data = build_problem_data(inst_type, cls, distribution, T, n)

            heuristic = Heuristic(pd_data, T,cost_weight = cw,time_weight = tw, prize_weight = pw)

            start = time.time()
            initial_route = heuristic.initialize_feasable(method="farthest_hotel")
            optimized_route = heuristic.solve(method="best_insertion")
            
            tabu_search = Tabu(optimized_route,pd_data,**params)
            tabu_route = tabu_search.solve()
            total_prize = tabu_route.get_total_prizes(pd_data)
            total_cost = tabu_route.get_total_costs(pd_data)
            total_profit_tabu = total_prize - total_cost

            tabu_route.print_route()
            end = time.time()
            elapsed_time = round(end - start,2)
            print(total_prize)

            gurobi = pd.read_csv(f'solutions{str(inst_type).replace("1","")}/{cls}/{distribution}/{T}_days/{n}/gurobi/stats.csv')
            total_profit_gurobi = float(gurobi.loc[0,"objective_value"])
            solution_status = gurobi.loc[0,'termination_condition']

            writer.writerow({
                'type': inst_type,
                'class': cls,
                'distribution': distribution,
                'n': n,
                'T':T,
                'cost_weight': cw,
                'time_weight': tw,
                'prize_weight': pw,
                'profit': round(total_profit_tabu,6),
                'time_taken': round(elapsed_time,6),
                'total_prize': round(total_prize,6),
                'total_cost': round(total_cost,2),
                "total_profit_tabu": round(total_profit_tabu,6),
                "total_profit_gurobi": round(total_profit_gurobi,6),
                'termination_condition': solution_status,
                'tabu_tenure': tabu_tenure, 'itx':itx
            })

def get_random_tabu():
    instance_names = [(cls,distribution,n_days,size) for cls in ['c1','r1','rc1'] for distribution in ['uniform'] for n_days in [2,4,7] for size in [10,20,30,40,50,60,70,80]]
    random.seed(42)
    selected = random.sample(instance_names,12)

    experiments = [(itx,tabu_tenure) for itx in range(100,1001,100) for tabu_tenure in [5,15,25,35]]
    sel_2 = []
    for cls,distribution,n_days,size in selected:
        for itx,tabu_tenure in experiments: 
            sel_2.append((cls,distribution,n_days,size,itx,tabu_tenure))
    
    return sel_2

def get_random_grasp(): 
    instance_names = [(cls,distribution,n_days,size) for cls in ['c1','r1','rc1'] for distribution in ['uniform'] for n_days in [2,4,7] for size in [10,20,30,40,50,60,70,80]]
    random.seed(42)
    selected = random.sample(instance_names,12)

    experiments = [(Max_TG,k) for Max_TG in range(10,101,15) for k in range(3,16,2)]
    sel_2 = []
    for cls,distribution,n_days,size in selected:
        for Max_TG,k in experiments: 
            sel_2.append((cls,distribution,n_days,size,Max_TG,k))
    
    return sel_2


if __name__ == "__main__":
    print("Started")

    start = time.time()
   
    main()

    print(round(time.time() - start,6))