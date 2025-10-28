import pandas as pd 
import numpy as np

def get_instance_data_heurstics(inst_type,cls,distribuition,n_days,n):
    """
    gets: address of the instance according to repo dir structure
 
    returns:
        c: distance matriz
        p: prizes per visiting nodes
        pk: prizes per visiting nodes in a certain order
        d: service times
        e: travel time matrix 
        a: lower bound for time windows
        b: upper bounds for time windows
        r: restaurant matrix that tells when each restaurant is opened
        h: the same as r, but for hotels 
        i: node index
        j: alias of node index
        k: order index
        t: day index
    """
    if inst_type == 1: 
        inst_type = ""
        
    hotels = pd.read_csv(f"instances{inst_type}/{cls}/{distribuition}/{n_days}_days/instance_{n}_hotels.csv")
    hotels_matrix = pd.DataFrame(index=range(1,n_days),columns=hotels.columns,data=1)


    restaurants = pd.read_csv(f"instances{inst_type}/{cls}/{distribuition}/{n_days}_days/instance_{n}_restaurants.csv")
    restaurants_matrix = pd.DataFrame(index=range(1,n_days+1),columns=restaurants.columns,data=1)

    instance = pd.read_csv(f"instances{inst_type}/{cls}/{distribuition}/{n_days}_days/{n}_attractions.csv",index_col=[0])
    prizes = pd.read_csv(f"instances{inst_type}/{cls}/{distribuition}/{n_days}_days/{n}_attractions_prizes.csv",index_col=[0])
    prizes_per_order = pd.read_csv(f"instances{inst_type}/{cls}/{distribuition}/{n_days}_days/{n}_attractions_prizes_per_order.csv",index_col=[0])
    
    early_times = instance['early_times']
    late_times = instance['late_times']
    early_times = pd.DataFrame([early_times.values], columns=early_times.index)
    late_times = pd.DataFrame([late_times.values], columns=late_times.index)
    early_times.index = [1]
    late_times.index = [1]

    Service_Times = instance['Service_Times']
    Service_Times = pd.DataFrame([Service_Times.values], columns=Service_Times.index)
                
    for day in range(2,n_days+1):
        early_times.loc[day] = early_times.loc[day-1]+24
        early_times.loc[day] = early_times.loc[day].round(2)
        late_times.loc[day] = late_times.loc[day-1]+24
        late_times.loc[day] = late_times.loc[day].round(2)



    
    coords = instance[['XCOORD.', 'YCOORD.']].values
    diff = coords[:,np.newaxis,:] - coords[np.newaxis,:,:] 
    distance_matrix = pd.DataFrame(np.sqrt(np.sum(diff**2,axis=-1)),columns=instance.index,index=instance.index).round(2)
    time_matrix = distance_matrix.div(30).round(2)
    hotels_matrix = hotels_matrix.transpose()
    restaurants_matrix = restaurants_matrix.transpose()

    dfs = [distance_matrix, prizes, prizes_per_order, Service_Times, time_matrix, 
       early_times, late_times, restaurants_matrix, hotels_matrix]

    for df in dfs:
        df.index = df.index.astype(str)
        df.columns = df.columns.astype(str)

    return distance_matrix,prizes,prizes_per_order,Service_Times,time_matrix,early_times,late_times,restaurants_matrix,hotels_matrix

def expand_ranges(df,c_name='Hotels'):
    expanded_data = []
    for row in df[c_name]:
        start, end = map(int, row.split(":"))
        for day,cell in enumerate(range(start, end + 1), start=1):
            expanded_data.append({"Day": day, c_name:cell})

    expanded_df = pd.DataFrame(expanded_data)

    result_df = expanded_df.pivot(index="Day", columns=c_name, values=c_name).notnull().astype(int)
    result_df = result_df.rename_axis(index={"Day":""}, axis=1)
    result_df.index.name = None
    result_df.columns.name = None
    return result_df

def compute_distance_matrix(df):
    phi = np.radians(df["XCOORD"].values)  
    lambd = np.radians(df["YCOORD"].values)  
    n = len(df)  
    Raio = 6371  
    c = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            phi1, phi2 = phi[i], phi[j]
            lambda1, lambda2 = lambd[i], lambd[j]
            dphi = abs(phi1 - phi2)
            dlambda = abs(lambda1 - lambda2)

            a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
            k = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
            c[i, j] = Raio * k

            # Optional adjustment for distances > 50km
            # if c[i, j] > 50:
            #     c[i, j] *= 0.8
    distances = pd.DataFrame(c, index=df.index, columns=df.index)
    distances.index.name = None
    distances.columns.name = None

    return distances

def compute_time_matrix(distance_matrix):
    n = distance_matrix.shape[0]
    e = np.zeros((n, n))

    # Compute time values based on conditions
    for i in range(n):
        for j in range(n):
            if distance_matrix.iloc[i, j] < 3:
                e[i, j] = distance_matrix.iloc[i, j] / 4
            elif 3 <= distance_matrix.iloc[i, j] < 10:
                e[i, j] = distance_matrix.iloc[i, j] / 20
            elif distance_matrix.iloc[i, j] >= 10:
                e[i, j] = distance_matrix.iloc[i, j] / 30

            # Optional rounding for values greater than 1
            # if e[i, j] > 1:
            #     e[i, j] = round(e[i, j])
    times = pd.DataFrame(e, index=distance_matrix.index, columns=distance_matrix.columns)
    times.index.name = None
    times.columns.name = None
    return times


def fetch_instances_aliano():

    hotels_matrix = pd.read_csv(f"real_instances/hotels_aliano.csv")
    hotels_matrix = expand_ranges(hotels_matrix)

    restaurants_matrix = pd.read_csv(f"real_instances/restaurants_aliano.csv")
    restaurants_matrix = expand_ranges(restaurants_matrix)
    
    hotels_matrix = hotels_matrix.transpose()
    hotels_matrix['Unnamed: 0'] = hotels_matrix.index
    first_column = hotels_matrix.pop('Unnamed: 0') 
    hotels_matrix.insert(0, 'Unnamed: 0', first_column) 
    hotels_matrix.index = hotels_matrix.index.astype(str)

    restaurants_matrix = restaurants_matrix.transpose()
    restaurants_matrix['Unnamed: 0'] = restaurants_matrix.index
    first_column = restaurants_matrix.pop('Unnamed: 0') 
    restaurants_matrix.insert(0, 'Unnamed: 0', first_column) 
    restaurants_matrix.index = restaurants_matrix.index.astype(str)


    instance = pd.read_csv("real_instances/Instancia_Aliano.csv",index_col=[0])
    instance.index = instance.index.astype(str)
    
    prizes = pd.read_csv("real_instances/Prizes_aliano.csv",index_col=[0])
    prizes = prizes.rename(columns={x:str(x) for x in prizes.columns})
    print(prizes.columns)
    prizes_per_order = pd.read_csv("real_instances/PrizesPerOrder_Aliano.csv",index_col=[0])
    prizes_per_order = prizes_per_order.rename(columns={x:str(x) for x in prizes_per_order.columns})
    distance_matrix = compute_distance_matrix(instance) 
    time_matrix = compute_time_matrix(distance_matrix)
    prizes = prizes.T.reset_index(drop=True)
    prizes.index.name = None
    prizes.columns.name = None
    prizes_per_order = prizes_per_order.rename(columns={f"x{x}":f'{x-1:.0f}' for x in range(2,87)}, index = {x:f"{x:.0f}" for x in prizes_per_order.index}).T
    prizes_per_order.columns.name = None
        
    # creating base for time windows based on early and late times of each node on the first day 
    # both of them should be dataframes with the index equal to the days and columns equal to the nodes 
    early_times = instance['early_times']
    late_times = instance['late_times']
    early_times = pd.DataFrame([early_times.values], columns=early_times.index)
    late_times = pd.DataFrame([late_times.values], columns=late_times.index)
    early_times.index = [1]
    late_times.index = [1]

    Service_Times = instance['Service_Times']
    Service_Times = pd.DataFrame([Service_Times.values], columns=Service_Times.index)
            
    early_times = pd.read_csv('real_instances/at_Aliano.csv')
    early_times.set_index('Dia',inplace=True)
    early_times.index.name = None
    late_times = pd.read_csv('real_instances/bt_Aliano.csv')
    late_times.set_index('Dia',inplace=True)
    late_times.index.name = None

    for j in hotels_matrix['Unnamed: 0']: 
        early_times[str(j)] = early_times[str(j)].min() - 24*(early_times.index[early_times[str(j)] == early_times[str(j)].min()].tolist()[0]-1)
        late_times[str(j)] = late_times[str(j)].min() - 24*(late_times.index[late_times[str(j)] == late_times[str(j)].min()].tolist()[0]-1)

        for day in range(1,len(early_times)): 
            early_times.loc[day+1,str(j)] = early_times.loc[day,str(j)] + 24  
            late_times.loc[day+1,str(j)] = late_times.loc[day,str(j)] + 24  
    
    for j in restaurants_matrix['Unnamed: 0']: 
        early_times[str(j)] = early_times[str(j)].min() - 24*(early_times.index[early_times[str(j)] == early_times[str(j)].min()].tolist()[0]-1)
        late_times[str(j)] = late_times[str(j)].min() - 24*(late_times.index[late_times[str(j)] == late_times[str(j)].min()].tolist()[0]-1)

    for day in range(1,len(early_times)): 
        early_times.loc[day+1,str(j)] = early_times.loc[day,str(j)] + 24  
        late_times.loc[day+1,str(j)] = late_times.loc[day,str(j)] + 24      


    return distance_matrix ,prizes,prizes_per_order,Service_Times,time_matrix ,early_times,late_times,restaurants_matrix  ,hotels_matrix

# print('TRADING INSTANCE TYPE')
# for j in get_instance_data_heurstics(1,'c1','normal',2,10):
#     print("="*100)
#     print(j)