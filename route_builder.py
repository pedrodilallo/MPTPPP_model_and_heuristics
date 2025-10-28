import pandas as pd
import numpy as np
from route import Route

def build_route_from_solution(solution_file, problem_data):
    """
    Builds a Route object from a solution CSV file.
    
    Args:
        solution_file (str): Path to the CSV file containing variables 'x', 'y', 'phi'.
        problem_data: ProblemData object with node IDs, matrices, and time window methods.
    
    Returns:
        Route: A configured Route object with nodes, days, and computed schedules.
    """
    # Read the solution CSV file
    df = pd.read_csv(solution_file)
    y_df = df[df['Variable'] == 'y']
    phi_df = df[df['Variable'] == 'phi']

    # Parse y variables to get the node sequence
    order_dict = {}
    for _, row in y_df.iterrows():
        if row['Value'] == 1.0:
            k = str(int(row['Index_1']))  # Position index as string
            i = str(row['Index_2'])       # Node ID as string
            order_dict[k] = i

    # Sort positions and build sequence
    sorted_k = sorted(order_dict.keys(), key=lambda x: int(x))
    sequence = [order_dict[k] for k in sorted_k]
    
    # Validate that the sequence ends with "0"
    if sequence[-1] != "0":
        raise ValueError("The route must end at node '0' according to the solution.")

    # Construct full node list starting with "0"
    nodes = np.array(["0"] + sequence, dtype=str)

    # Parse phi variables to assign days
    day_dict = {}
    for _, row in phi_df.iterrows():
        if row['Value'] == 1.0:
            i = str(row['Index_1'])      # Node ID as string
            t = str(int(row['Index_2'])) # Day as string
            day_dict[i] = t

    # Assign days: starting "0" is day "1", others from phi
    days = ["1"] + [day_dict[node] for node in sequence]
    days = np.array(days, dtype=str)

    # Define visited and unvisited sets
    visited_attractions = np.array([n for n in nodes if n in problem_data.attraction_ids], dtype=str)
    visited_restaurants = np.array([n for n in nodes if n in problem_data.restaurant_ids], dtype=str)
    visited_hotels = np.array([n for n in nodes if n in problem_data.hotel_ids], dtype=str)

    unvisited_attractions = np.setdiff1d(problem_data.attraction_ids, visited_attractions)
    unvisited_restaurants = np.setdiff1d(problem_data.restaurant_ids, visited_restaurants)
    unvisited_hotels = np.setdiff1d(problem_data.hotel_ids, visited_hotels)

    # Initialize the Route object
    route = Route(
        nodes=nodes,
        days=days,
        attractions=problem_data.attraction_ids,
        restaurants=problem_data.restaurant_ids,
        hotels=problem_data.hotel_ids,
        visiting_times=None,
        slack_windows=None
    )

    # Compute visiting times and slack windows
    route.update_schedule(problem_data)

    # Set visited attributes
    route.visited_attractions = visited_attractions
    route.visited_restaurants = visited_restaurants
    route.visited_hotels = visited_hotels

    return route