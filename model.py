import os
import pandas as pd 
import numpy as np
import gurobipy as gp 
from gurobipy import GRB
from gurobipy import gurobi, read, GRB
from pyomo.environ import *
from pyomo.opt import SolverFactory
from pyomo.opt import TerminationCondition, SolverStatus



def get_instance_data(cls,distribuition,n_days,n):

    hotels = pd.read_csv(f"instances3/{cls}/{distribuition}/{n_days}_days/instance_{n}_hotels.csv")
    hotels_matrix = pd.DataFrame(index=range(1,n_days),columns=hotels.columns,data=1)
    restaurants = pd.read_csv(f"instances3/{cls}/{distribuition}/{n_days}_days/instance_{n}_restaurants.csv")
    restaurants_matrix = pd.DataFrame(index=range(1,n_days+1),columns=restaurants.columns,data=1)

    instance = pd.read_csv(f"instances3/{cls}/{distribuition}/{n_days}_days/{n}_attractions.csv",index_col=[0])
    prizes = pd.read_csv(f"instances3/{cls}/{distribuition}/{n_days}_days/{n}_attractions_prizes.csv",index_col=[0])

    prizes = prizes.rename(columns={x:int(x) for x in prizes.columns})
    prizes_per_order = pd.read_csv(f"instances3/{cls}/{distribuition}/{n_days}_days/{n}_attractions_prizes_per_order.csv",index_col=[0])
    prizes_per_order = prizes_per_order.rename(columns={x:int(x) for x in prizes_per_order.columns})

    early_times = instance['early_times']
    late_times = instance['late_times']
    early_times = pd.DataFrame([early_times.values], columns=early_times.index)
    late_times = pd.DataFrame([late_times.values], columns=late_times.index)
    early_times.index = [1]
    late_times.index = [1]

    Service_Times = instance['Service_Times']
    Service_Times = pd.DataFrame([Service_Times.values], columns=Service_Times.index)
    
    true_hotels = hotels_matrix.columns
    true_restaurants = restaurants_matrix.columns

    for day in range(2,n_days+1):

        early_times.loc[day] = early_times.loc[day-1]+24
        early_times.loc[day] = early_times.loc[day].round(2)
        late_times.loc[day] = late_times.loc[day-1]+24
        late_times.loc[day] = late_times.loc[day].round(2)


    coords = instance[['XCOORD.', 'YCOORD.']].values
    diff = coords[:,np.newaxis,:] - coords[np.newaxis,:,:] 
    distance_matrix = pd.DataFrame(np.sqrt(np.sum(diff**2,axis=-1)),columns=instance.index,index=instance.index).round(2)
    time_matrix = distance_matrix.div(30).round(2)


    c_dict = {}
    for i in distance_matrix.index:
        for j in distance_matrix.columns:
            c_dict[(i, j)] = distance_matrix.at[i, j]

    e_dict = {}
    for i in time_matrix.index:
        for j in time_matrix.columns:
            e_dict[(i, j)] = time_matrix.at[i, j]

    p_k_i = {}
    for k in prizes_per_order.index:
        for i in prizes_per_order.columns:
            p_k_i[(k, i)] = prizes_per_order.at[k, i]


    a_ti = {}
    for t in early_times.index:
        for i in early_times.columns:
            a_ti[(t, i)] = early_times.at[t, i]
    b_ti = {}
    for t in late_times.index:
        for i in late_times.columns:
            b_ti[(t, i)] = late_times.at[t, i]
    R_t = {}
    for t in restaurants_matrix.index:
        open_restaurants = restaurants_matrix.columns[restaurants_matrix.loc[t] == 1].astype(int).tolist()
        R_t[t] = set(open_restaurants)

    H_t = {}
    for t in hotels_matrix.index:
        open_hotels = hotels_matrix.columns[hotels_matrix.loc[t] == 1].astype(int).tolist()
        H_t[t] = set(open_hotels)

    i = instance.index
    j = i
    return c_dict,prizes,p_k_i,Service_Times,e_dict,a_ti,b_ti,R_t,H_t,i,j,prizes_per_order.index,early_times.index

def get_results(model): 
    data = []

    for var in model.component_objects(Var, active=True):
        varobject = getattr(model, str(var))
        varname = varobject.name
        var_values = varobject.extract_values()
        for index, var_value in var_values.items():
            entry = {'Variable': varname}
            if not isinstance(index, tuple):
                index = (index,)
            for idx_num, idx_val in enumerate(index):
                entry[f'Index_{idx_num+1}'] = idx_val
            entry['Value'] = var_value
            data.append(entry)

    df = pd.DataFrame(data)
    cols = ['Variable'] + [col for col in df.columns if col.startswith('Index_')] + ['Value']
    df = df[cols]
    return df

instances = [(cls,distribuition,n_days,size) for cls in ['c1','r1','rc1'] for distribuition in ['uniform'] for n_days in [2,4,7] for size in [10,20,30,40,50,60,70,80]]

for cls,distribuition,n_days,n in instances:
    c,p,p_k_i,d,e,a,b,R_t,H_t,i,j,k,t = get_instance_data(cls,distribuition,n_days,n)
    
    M = 24*n_days + 1000
    
    T_f = n_days
    p = p.iloc[0].to_dict()
    d = d.iloc[0].to_dict()
    model = ConcreteModel()      
    model.N = Set(initialize=i)
    model.N.pprint()
    model.T = RangeSet(1, T_f)
    model.K = RangeSet(0, len(i)-1)
    model.A = Set(initialize=c.keys(), dimen=2)
    model.K3 = RangeSet(0, len(i)-2)
    model.T_minus_1 = RangeSet(1, T_f - 1)

    # Parameters
    model.c = Param(model.A, initialize=c)
    model.p = Param(model.N, initialize=p)
    model.p_k_i = Param(model.K, model.N, initialize=p_k_i)
    model.w0 = Param(initialize=0)
    model.d = Param(model.N, initialize=d)
    model.e = Param(model.A, initialize=e)
    model.a = Param(model.T, model.N, initialize=a)
    model.b = Param(model.T, model.N, initialize=b)
    model.M = Param(initialize=M)
    model.R_t = Param(model.T, within=Any, initialize=R_t)
    model.H_t = Param(model.T, within=Any, initialize=H_t)


    # Decision Variables
    model.x = Var(model.A, domain=Binary)
    model.y = Var(model.K, model.N, domain=Binary)
    model.phi = Var(model.N, model.T, domain=Binary)
    model.w = Var(model.N, domain=NonNegativeReals)
    model.w_it = Var(model.N, model.T, domain=NonNegativeReals)

    for i in model.N:
        model.x[i,i].fix(0)

    def objective(model):
        return sum((model.p_k_i[k, i] + model.p[i]) * model.y[k, i] for k in model.K for i in model.N)- sum(model.c[i, j] * model.x[i, j] for (i, j) in model.A)
    model.obj = Objective(rule=objective, sense=maximize)

    def constraint_sai_n1_rule(model): #ok
        return sum(model.x[0, j] for j in model.N) == 1
    model.constraint_sai_n1 = Constraint(rule=constraint_sai_n1_rule)

    def constraint_chega_n1_rule(model): #ok
        return sum(model.x[i, 0] for i in model.N) == 1
    model.constraint_chega_n1 = Constraint(rule=constraint_chega_n1_rule)


    def constraint_ordem_j_rule(model,j): #ok
        return sum(model.x[i, j] for i in model.N) == sum(model.y[k, j] for k in model.K)
    model.constraint_ordem_j = Constraint(model.N, rule=constraint_ordem_j_rule)


    def constraint_ordem_i_rule(model, i): #ok
        return sum(model.x[i, j] for j in model.N) == sum(model.y[k, i] for k in model.K)
    model.constraint_ordem_i = Constraint(model.N, rule=constraint_ordem_i_rule)

    def constraint_visita_1_primeiro_rule(model, j):  #ok
        return model.x[0, j] == model.y[0, j]
    model.constraint_visita_1_primeiro = Constraint(model.N, rule=constraint_visita_1_primeiro_rule)

    def constraint_ij_consecutivos_rule(model, i, j, k): #ok
        if k > 0:
            return model.x[i, j] >= model.y[k - 1, i] + model.y[k, j] - 1
        return Constraint.Skip
    model.constraint_ij_consecutivos = Constraint(model.N, model.N, model.K, rule=constraint_ij_consecutivos_rule)

    def constraint_elimina_simetricas_rule(model, k): #ok
        return sum(model.y[k, i] for i in model.N) >= sum(model.y[k + 1, j] for j in model.N)
    model.constraint_elimina_simetricas = Constraint(model.K3, rule=constraint_elimina_simetricas_rule)

    def constraint_dia_ordem_rule(model, i): #ok
        return sum(model.phi[i, t] for t in model.T) == sum(model.y[k, i] for k in model.K)
    model.constraint_dia_ordem = Constraint(model.N, rule=constraint_dia_ordem_rule)

    def constraint_tempo_primeiro_no_rule(model, j): #ok
        if j != 0:
            return model.w[j] >= model.w0 + model.e[0, j] * model.x[0, j] - model.M * (1 - model.x[0, j])
        return Constraint.Skip
    model.constraint_tempo_primeiro_no = Constraint(model.N, rule=constraint_tempo_primeiro_no_rule)

    def constraint_tempo_todos_nos_rule(model, i, j): # ok
        if i != j and i != 0:
            return model.w[j] >= model.w[i] + model.d[i] * model.x[i, j] + model.e[i, j] * model.x[i, j] - model.M * (1 - model.x[i, j])
        return Constraint.Skip
    model.constraint_tempo_todos_nos = Constraint(model.N, model.N, rule=constraint_tempo_todos_nos_rule)

    def constraint_tempo_dia_rule(model, t, i): #ok
        return model.w_it[i, t] <= model.M * model.phi[i, t]
    model.constraint_tempo_dia = Constraint( model.T,model.N, rule=constraint_tempo_dia_rule)

    def constraint_acopla_tempos_rule(model, i): #ok
        return model.w[i] == sum(model.w_it[i, t] for t in model.T)
    model.constraint_acopla_tempos = Constraint(model.N, rule=constraint_acopla_tempos_rule)

    def constraint_janelas_tempo_lower_rule(model, i, t): #ok
        return model.w_it[i,t] >= model.a[t,i] - model.a[t,i] * (1 - model.phi[i, t])
    model.constraint_janelas_tempo_lower = Constraint(model.N, model.T, rule=constraint_janelas_tempo_lower_rule)

    def constraint_janelas_tempo_upper_rule(model, i, t): #ok
        return model.w_it[i,t] <= model.b[t,i] - model.b[t,i] * (1 - model.phi[i, t])
    model.constraint_janelas_tempo_upper = Constraint(model.N, model.T, rule=constraint_janelas_tempo_upper_rule)

    def constraint_restaurante_rule(model, t):
        return sum(model.phi[i, t] for i in model.R_t[t]) == 1
    model.constraint_restaurante = Constraint(model.T, rule=constraint_restaurante_rule)

    def constraint_hotel_rule(model, t):
        return sum(model.phi[i,t] for i in model.H_t[t]) == 1
    model.constraint_hotel = Constraint(model.T_minus_1, rule=constraint_hotel_rule)

    def constraint_one_node_per_order_rule(model, i): #ok
        return sum(model.y[k, i] for k in model.K) <= 1
    model.constraint_one_node_per_order = Constraint(model.N,rule=constraint_one_node_per_order_rule)

    def constraint_one_visit_per_node_rule(model, k): #ok
        return sum(model.y[k, i] for i in model.N) <= 1
    model.constraint_one_visit_per_node = Constraint(model.K, rule=constraint_one_visit_per_node_rule)

    solver = SolverFactory('gurobi_direct')
    solver.options['TimeLimit'] = 3600
    solver.options['SoftMemLimit'] = 14

    results = solver.solve(model,tee=True, report_timing = True, load_solutions=False)

    if solver._solver_model.Status == 17:  # Memory limit reached
        results.solver.termination_condition = TerminationCondition.resourceInterrupt
        results.solver.status = SolverStatus.warning
    
    model.solutions.load_from(results)        
    print(f"Solver Status: {results.solver.status}")
    print(f"Termination Condition: {results.solver.termination_condition}")
    stats = {}

    grb = solver._solver_model
    stats = {
        'objective_value': grb.ObjVal if grb.SolCount > 0 else None,
        'termination_condition': str(results.solver.termination_condition),
        'number_of_variables': model.nvariables(),
        'number_of_constraints': model.nconstraints(),
        'mip_gap': grb.MIPGap if hasattr(grb, 'MIPGap') else None,
        'runtime': grb.Runtime,
        'best_bound': grb.ObjBound,
        'node_count': results.solver.statistics.get('branch_and_bound', {}).get('nodes', None),}
    
    stats = pd.DataFrame([stats])

    stats.to_csv(f"solutions3/{cls}/{distribuition}/{n_days}_days/{n}/gurobi/stats.csv",index=False)
    master_path = "solutions3/master_stats.csv"

    if os.path.exists(master_path):                    # Se existir, carregar e concatenar com os novos dados
        master_df = pd.read_csv(master_path)
        master_df = pd.concat([master_df, stats], ignore_index=True)
    else:
        master_df = stats

    master_df.to_csv(master_path, index=False)
    variables = get_results(model)
    variables.to_csv(f"solutions3/{cls}/{distribuition}/{n_days}_days/{n}/gurobi/variables.csv",index=False)

