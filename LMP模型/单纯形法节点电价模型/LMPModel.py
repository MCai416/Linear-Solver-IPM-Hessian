import Simplex 
import numpy as np 
import pandas as pd 

#全局变量
file = "LMP模型模版.xlsx" 

df = pd.read_excel(file, sheet_name = None)

Bid_df = df['机组报价']
Gen_Lim_df = df['机组出力上下限']
Ramp_Lim_df = df['机组爬坡上下限'] 
Line_Lim_df = df['直流传输容量']
GSDF_df = df['GSDF'] #Generation Shift Distribution Factor 
Boundary_df = df['边界条件']

#获取数据
def get_time(segment_hours = [6, 6, 4, 5, 3]): 
    columns = np.ndarray([96], dtype = object) 
    hours = np.zeros(columns.shape[0])
    for i in range(96): 
        hour = int((i+1)/4) 
        hours[i] = hour 
        minute = 15*np.mod(i+1,4) 
        if minute == 0: 
            columns[i] = str(hour)+":00"
        else: 
            columns[i] = str(hour) + ":" + str(minute)
        if hour < 10: 
            columns[i] = "0" + columns[i] 
            
    segment = np.zeros(96).astype(int) 
    segment[0:segment_hours[0]*4] = 1
    for i in range(1, len(segment_hours)): 
        segment[sum(segment_hours[0:i])*4:sum(segment_hours[0:i+1])*4] = i+1 
    
    hours = np.mod(np.roll(hours, 1), 24) 

    time_segment = np.array([columns, segment, hours]).transpose() 
    return time_segment 

def get_grid_param(): 
    Node_LS = np.concatenate((np.array(['平衡节点']), np.array(GSDF_df.columns[1:])))
    Line_LS = np.array(GSDF_df.iloc[:,0])

    GSDF = np.array(GSDF_df.iloc[:,1:])
    return Node_LS, Line_LS, GSDF 

def get_boundary(Node_LS): 
    #正数为负荷，负数为出力 
    dates = np.unique(Boundary_df['日期']) 
    times = np.unique(Boundary_df['时间']) 

    boundary_arr = np.zeros([dates.shape[0], times.shape[0], Node_LS.shape[0]]) #后期改成96
    for d in range(dates.shape[0]): 
        for t in range(times.shape[0]):
            select_index = np.logical_and(dates == dates[d], times == times[t]) 
            select_boundary = Boundary_df.iloc[select_index, 2:]
            for n in range(select_boundary.shape[0]): 
                if select_boundary.iloc[n, 0] == '负荷': 
                    boundary_arr[d, t, Node_LS == select_boundary.iloc[n,1]] = select_boundary.iloc[n, 2]
                elif select_boundary.iloc[n, 0] == '出力': 
                    boundary_arr[d, t, Node_LS == select_boundary.iloc[n,1]] = -select_boundary.iloc[n, 2]
    return dates, boundary_arr 

def get_line_limit(Line_LS): #可能需要考虑时间，这一版暂时不考虑时间
    Line_lim = np.zeros([Line_LS.shape[0], 3]) 
    for i in range(Line_Lim_df.shape[0]): 
        Line_lim[np.array(Line_Lim_df.iloc[i, 0] == Line_LS)] = np.array(Line_Lim_df.iloc[np.array(Line_Lim_df.iloc[:, 0] == Line_LS[i]), 1:], dtype = float)[0]
    return Line_lim 

def get_gen_limit(dates, time_segment): 
    #这里打算返回一个三维数组 

    Gen_LS = np.unique(Gen_Lim_df['机组'])
    Gen_limit = np.zeros([dates.shape[0], time_segment.shape[0], Gen_LS.shape[0], 3])

    for k in range(dates.shape[0]):
        for i in range(Gen_Lim_df.shape[0]): 
            x = np.argmax(Gen_Lim_df.iloc[i, 0] == Gen_LS) 
            y0 = np.argmax(Gen_Lim_df.iloc[i, 3] == time_segment[:,0])
            y1 = np.argmax(Gen_Lim_df.iloc[i, 4] == time_segment[:,0]) 
            Gen_limit[k, y0:y1+1, x, 0] = Gen_Lim_df.iloc[i, 5] 
            Gen_limit[k, y0:y1+1, x, 1] = Gen_Lim_df.iloc[i, 6] 
        
        for i in range(Ramp_Lim_df.shape[0]): 
            x = np.argmax(Ramp_Lim_df.iloc[i, 0] == Gen_LS) 
            y0 = np.argmax(Ramp_Lim_df.iloc[i, 3] == time_segment[:,0])
            y1 = np.argmax(Ramp_Lim_df.iloc[i, 4] == time_segment[:,0]) 
            Gen_limit[k, y0:y1+1, x, 2] = Ramp_Lim_df.iloc[i, 7]*60*24/time_segment.shape[0] #改成每15分钟 

    return Gen_LS, Gen_limit 

def get_bid(Gen_limit, Node_LS, Gen_LS, dates, time_segment): 

    #先把报价数据按机组和日期整理好，然后静态的出力上下限应用
    bid = np.zeros([dates.shape[0], time_segment.shape[0], Gen_LS.shape[0], 10, 6])*np.nan
    for i in range(Bid_df.shape[0]): 
        g = np.argmax(Bid_df.iloc[i, 0] == Gen_LS) 
        d = np.argmax(Bid_df.iloc[i, 2] == dates) 
        s = Bid_df.iloc[i, 3] - 1
        bid[d, :, g, s, 0] = np.argmax(Bid_df.iloc[i, 1] == Node_LS) 
        bid[d, :, g, s, 1] = g 
        bid[d, :, g, s, 2] = Bid_df.iloc[i, 4] 
        bid[d, :, g, s, 3] = Bid_df.iloc[i, 5] 
        bid[d, :, g, s, 4] = bid[d, :, g, s, 2] - bid[d, :, g, s, 1] 
        bid[d, :, g, s, 5] = Bid_df.iloc[i, 6] 
    
    #静态：机组出力上下限
    for g in range(Gen_LS.shape[0]): 
        for d in range(dates.shape[0]): 
            for s in range(bid.shape[3]): 
                bid[d, :, g, s, 2] = np.max([bid[d, :, g, s, 2], Gen_limit[d, :, g, 0]], axis = 0)
                bid[d, :, g, s, 3] = np.max([bid[d, :, g, s, 3], Gen_limit[d, :, g, 1]], axis = 0)
            bid[d, :, g, :, 4] = bid[d, :, g, :, 3] - bid[d, :, g, :, 2] 

    return bid 

time_segment = get_time() 
Node_LS, Line_LS, GSDF = get_grid_param() 
dates, Boundary = get_boundary(Node_LS) #日期，时间，[节点1负荷，节点2负荷等等] 
Line_limit = get_line_limit(Line_LS) 
Gen_LS, Gen_limit = get_gen_limit(dates, time_segment) #机组，日期，时间，[最小, 最大, 15分钟爬坡]

#bid后期还需要二次处理（静态可以通过get_bid内部解决，动态需要提取某一个时刻点）
Bid_raw = get_bid(Gen_limit, Node_LS, Gen_LS, dates, time_segment) #机组，日期，时间，报价段，[节点，最小出力，最大出力，dQ，报价] 
#输入simplex里面，还需要去除nan，添加爬坡限制 
#看来需要用动态规划（贝尔曼的方式），但状态函数可能非常多 

d = 0
t = 0 

bid_dt = Bid_raw[d, t].reshape(-1, 6) 
bid_dt = bid_dt[~np.all(np.isnan(bid_dt), axis = 1)] 

bid_dt = bid_dt[bid_dt[:,4] >= 0] #在限制机组出力的过程中，会遇到某些报价段下限大于上限的情况，去除掉

#目标函数
c = bid_dt[:,-1] 

#假设线损为0（后续可以加上线损模型 %）
#固定线损的情况下，可以直接load*(1+x%)

#电力平衡约束 
Alambda = np.ones([1, bid_dt.shape[0]]) 
blambda = np.array([np.sum(Boundary[d, t])])

lambda_columns = np.array(['系统平衡']) 

#潮流约束 
gen_node_index = bid_dt[:,0].astype(int) - 1 
gen_node_index = gen_node_index[gen_node_index >= 0] 
Atau = np.zeros([GSDF.shape[0], bid_dt.shape[0]])*np.nan
for i in range(bid_dt.shape[0]): 
    if bid_dt[i, 0] == 0: 
        Atau[:, i] = np.zeros(GSDF.shape[0]) 
    else: 
        Atau[:, i] = GSDF[:, int(bid_dt[i, 0]-1)]

bboundary = np.matmul(GSDF, Boundary[d, t, 1:]) 
btau_min = Line_limit[:, 0] + bboundary 
btau_max = Line_limit[:, 1] + bboundary 

tau_min_columns = np.zeros_like(btau_min, dtype = object)
for i in range(tau_min_columns.shape[0]): 
    tau_min_columns[i] = '反向潮流-' + Line_LS[i]

tau_max_columns = np.zeros_like(btau_max, dtype = object) 
for i in range(tau_min_columns.shape[0]): 
    tau_max_columns[i] = '正向潮流-' + Line_LS[i]


#电力平衡约束的线损部分：L(z) = z*a%，其中a是潮流线损系数 
Alambda_loss_g = np.matmul(Line_limit[:,2].reshape(1, -1), Atau)
blambda_loss_g = np.matmul(Line_limit[:,2].reshape(1, -1), bboundary)

Alambda = Alambda - Alambda_loss_g #左边 g - lGg #Atau是GSDF的机组版本，而不是用节点 
blambda = blambda - blambda_loss_g #右边 d - lGd 

#机组出力约束/爬坡约束
#Bid_raw里面，如果要计算下一个时刻点，就需要给定上一个时刻点的出力和爬坡约束
#这里认为出力约束和爬坡约束是同一个约束，套上一个min/max即可，如果被套上了，后期还可以区分一下影子价格 
Amu = np.identity(bid_dt.shape[0]) 
bmu_min = np.zeros_like(bid_dt[:,4]) #每一段报价都独立分开 
bmu_max = bid_dt[:,4] 

mu_min_columns = np.zeros_like(bmu_min, dtype = object)
for i in range(mu_min_columns.shape[0]): 
    mu_min_columns[i] = '出力上限-' + Gen_LS[bid_dt[i, 1].astype(int)] 

mu_max_columns = np.zeros_like(bmu_max, dtype = object) 
for i in range(mu_max_columns.shape[0]): 
    mu_max_columns[i] = '出力下限-' + Gen_LS[bid_dt[i, 1].astype(int)] 

shadow_columns = np.concatenate((lambda_columns, tau_max_columns, tau_min_columns, mu_max_columns, mu_min_columns))

simplex_columns = np.concatenate((tau_min_columns, mu_min_columns, lambda_columns, tau_max_columns, mu_max_columns))
#标准化Simplex输入 
Aeq = Alambda 
beq = blambda 

Age = np.concatenate((Atau, Amu), axis = 0)
bge = np.concatenate((btau_min, bmu_min), axis = 0)


Ale = np.concatenate((Atau, Amu), axis = 0) 
ble = np.concatenate((btau_max, bmu_max), axis = 0) 

Abl = np.identity(c.shape[0]) 
bbl = np.zeros(Abl.shape[1]) 

Abu = np.array([]) 
bbu = np.array([]) 

model = Simplex.Simplex_Algorithm(-c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl) 
#c_dual, Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual, bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual = Simplex.get_dual(c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl)
#model_dual = Simplex.Simplex_Algorithm(c_dual, Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual, bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual) 

#bid加上机组数据，不然算不了机组出力 
#反算：1）各机组出力，2）影子价格，3）节点电价，4）系统总成本 
#节点价格直接用一阶条件算（套公式）
#爬坡：其实不难，给定初始值后，逐点计算即可 
#输出：各机组出力，各节点价格 
#然后是MILP 

#出清输出：
tindex = pd.DataFrame(np.array([dates[d], time_segment[t, 0]]).reshape(1, -1), columns = ['日期', '时间']) 
#1)机组出力 
clear_gen_arr = np.zeros_like(Gen_LS).astype(float)
for i in range(Gen_LS.shape[0]): 
    clear_gen_arr[i] = np.sum(model.xi[bid_dt[:,1] == i]) 

clear_gen = pd.DataFrame(clear_gen_arr.reshape(1, -1), columns = list(Gen_LS[bid_dt[:,1].astype(int)])) 
clear_gen = pd.concat([tindex, clear_gen], axis = 1) 
clear_gen = clear_gen.set_index(['日期', '时间'])

#2）影子价格表 
clear_shadow = pd.DataFrame(model.shadow.reshape(1, -1), columns = simplex_columns) 
clear_shadow['系统平衡'] = -clear_shadow['系统平衡']
clear_shadow = clear_shadow[shadow_columns] #重新排布 
clear_shadow = pd.concat([tindex, clear_shadow], axis = 1) 
clear_shadow = clear_shadow.set_index(['日期', '时间'])

#3）节点价格表 
index_begin = 0 
index_end = 0 
index_end += btau_min.shape[0] 
shadow_tau_min = -model.shadow[index_begin:index_end] 

index_begin = index_end 
index_end += bmu_min.shape[0] 
shadow_mu_min = -model.shadow[index_begin:index_end] 

index_begin = index_end 
index_end += blambda.shape[0] 
shadow_lambda = -model.shadow[index_begin:index_end] 

index_begin = index_end 
index_end += btau_max.shape[0] 
shadow_tau_max = -model.shadow[index_begin:index_end] 

index_begin = index_end 
index_end += bmu_max.shape[0] 
shadow_mu_max = -model.shadow[index_begin:index_end] 

MCP = np.zeros([Node_LS.shape[0]])

MCP[0] = shadow_lambda 
MCP[1:] = shadow_lambda*(1 - np.matmul(Line_limit[:,2], GSDF)) + np.matmul((shadow_tau_max - shadow_tau_min), GSDF) 
clear_MCP = pd.DataFrame(MCP.reshape(1, -1), columns = Node_LS) 
clear_MCP = pd.concat([tindex, clear_MCP], axis = 1) 
clear_MCP = clear_MCP.set_index(['日期', '时间']) 