import sys
sys.path.append("../") 
from LP_PDIPM_H import Linear_Programming 

import numpy as np 
import pandas as pd 
from copy import deepcopy 

max_segments = 10 

#这里尽量想要把problem formulation直接用跨时态的方式表示（如果有爬坡约束直接爬坡约束）
#这里没有KKT，所以不强求所有影子价格都是>0。但为了验证这里有个model.feas 

#报价表，出力上下限表 
def bid_process(bid_df, gen_limit, node_list, time_len = 1, max_segments = 10):
    #单日表，多日则需要append     
    gen_list = np.unique(bid_df['机组']) 
    node_match = np.zeros(gen_list.shape[0])*np.nan 
    for i in range(gen_list.shape[0]): 
        select_gen = np.array(gen_list[i] == bid_df['机组']) 
        node_str = bid_df['所在节点'].iloc[select_gen].iloc[0] 
        node_match[i] = np.argmax(node_str == np.array(node_list)) 

    node_match = node_match.astype(int) 

    bid_arr = np.zeros([gen_list.shape[0], time_len, max_segments, 4])*np.nan #机组、时间、段数、[出力下限、出力上限、出力区间、报价] 

    for i in range(gen_list.shape[0]): 
        select_gen = np.array(gen_list[i] == bid_df['机组']) 
        bid_select = bid_df.iloc[select_gen, -3:].values 
        bid_select = np.tile(np.expand_dims(bid_select, 0), (time_len, 1, 1)) #第二个轴本身就是价格 
        bid_arr[i, :, :bid_select.shape[1], :3] = bid_select 

    #机组出力上下限整理 
    for i in range(gen_limit.shape[0]): 
        gen_match = np.argmax(gen_limit['机组'].iloc[i] == gen_list) 
        begin = gen_limit['开始时间'].iloc[i]
        end = gen_limit['结束时间'].iloc[i]
        qmin = gen_limit['出力下限'].iloc[i]
        qmax = gen_limit['出力上限'].iloc[i] 

        bid_arr[gen_match, begin:end, :, 0] = np.max([bid_arr[gen_match, begin:end, :, 0], np.ones_like(bid_arr[gen_match, begin:end, :, 0])*qmin], axis = 0) 
        bid_arr[gen_match, begin:end, :, 1] = np.min([bid_arr[gen_match, begin:end, :, 1], np.ones_like(bid_arr[gen_match, begin:end, :, 1])*qmax], axis = 0) 

    bid_arr = bid_arr[:, :, :, [0, 1, 3, 2]] #顺序调整 

    bid_arr[: ,:, :, 2] = bid_arr[:, :, :, 1] - bid_arr[:, :, :, 0] #出力上下限限制 
    return gen_list, node_match, bid_arr #机组报价表，以及记录节点位置，出力上下限等 

#负荷/出力边界表（+负荷,-边界）
def load_process(load_df, node_list, time_len = 1): 

    load_arr = np.zeros([len(node_list), time_len]) #节点、时间、负荷
    for i in range(load_df.shape[0]): 
        t = load_df['时间'].iloc[i] 
        node_match = np.argmax(load_df['所在节点'].iloc[i] == np.array(node_list)) 
        load_arr[node_match, t] = load_df['MW'].iloc[i] 
        
    return load_arr 

#主函数的成本系数 
def get_c(bid_arr, node_match, dropna = True): 

    c = np.zeros(bid_arr.shape[0]*bid_arr.shape[1]*bid_arr.shape[2]) 
    pl = np.zeros_like(c) #分段出力上限 
    n_identity = np.zeros_like(c).astype(int) 
    g_identity = np.zeros_like(c).astype(int) 
    t_identity = np.zeros_like(c).astype(int)
    counter_identity = np.zeros_like(c).astype(int) 
    #优先级是 1)报价段 2)机组 3)时间 

    counter = 0 
    cumul = 0
    for t in range(bid_arr.shape[1]): 
        for g in range(bid_arr.shape[0]): 
            shape = bid_arr[g, t, :, 3].shape[0]
            c[cumul:cumul+shape] = bid_arr[g, t, :, 3] 
            pl[cumul:cumul+shape] = bid_arr[g, t, :, 2] 
            n_identity[cumul:cumul+shape] = node_match[g]
            g_identity[cumul:cumul+shape] = g 
            t_identity[cumul:cumul+shape] = t 
            counter_identity[cumul:cumul+shape] = counter 
            counter += 1 
            cumul += shape 

    if dropna: 
        select = ~np.isnan(c)
        c = c[select] 
        pl = pl[select] 
        g_identity = g_identity[select] 
        t_identity = t_identity[select] 
        counter_identity = counter_identity[select] 
        n_identity = n_identity[select] 

    #identity是为了后面的爬坡约束求和用 
    return c, pl, g_identity, t_identity, counter_identity, n_identity 

#到时候机组出力求和用 
def enum(arr): 
    num_unique = np.unique(arr) 
    out_arr = np.zeros([arr.shape[0], num_unique.shape[0]]) 
    for i in range(num_unique.shape[0]): 
        select = np.array(num_unique[i] == arr) 
        out_arr[select, num_unique[i]] = 1 
    
    return out_arr 

#PTDF的列和line_limit一致 
def rearrange_distribution_factor(distribution_factor, line_list): 
    new_index = np.zeros(len(line_list)) 
    for i in range(distribution_factor.shape[0]): 
        new_index[np.argmax(distribution_factor.index[i] == np.array(line_list))] = i 

    #print(new_index) 
    return distribution_factor.iloc[new_index.astype(int)] 

params = pd.read_excel("LMP模型模版 试卷六-75.xlsx", sheet_name = None) 

distribution_factor = params['潮流分布'] 
distribution_factor = distribution_factor.set_index(distribution_factor.columns[0]) 

line_limit = params['直流传输容量'] 
line_limit = line_limit.set_index(line_limit.columns[0]) 

load_border = params['边界条件'] 
load_border = load_border.set_index(load_border.columns[0]) 

time_len = load_border.shape[0] #时间调整 (unique 日期 时间)
time_list = load_border['时间'] 

line_list = np.array(line_limit.index) 
node_list = ['平衡节点'] + list(distribution_factor.columns) 
PTDF = rearrange_distribution_factor(distribution_factor, line_list) 
node0_palceholder = pd.DataFrame(np.zeros(PTDF.shape[0]), index = PTDF.index, columns = ['平衡节点'])
PTDF = pd.concat([node0_palceholder, PTDF], axis = 1)

bid = params['机组报价'] 
gen_limit = params['机组出力上下限'] 
load = params['边界条件'] 
ramp_limit = params['机组爬坡上下限'] #这里先不看爬坡上下限 

#报价表整理 
gen_list, node_match, bid_arr = bid_process(bid, gen_limit, node_list, time_len = time_len) 
#bid_arr1 = np.concatenate((bid_arr, bid_arr), axis = 1) #根据时间concatenate
bid_arr1 = deepcopy(bid_arr) 

#边界整理 
load_arr = load_process(load, node_list, time_len = time_len) 
#load_arr1 = np.concatenate((load_arr, load_arr), axis = 1) 
load_arr1 = deepcopy(load_arr) 

#主问题  
c, pl, gi, ti, ci, ni = get_c(bid_arr1, node_match) 
#gi：第几个机组，ti：第几个时间段，ci：unique_index，ni：第几个节点 

#约束：负荷平衡 load balance(lb)，出力约束 gen_limit(gl)，潮流约束 power transfer limit (ptl) ，爬坡约束 ramp limit (rl)

#负荷平衡约束（还需要加上线损，还没加上）
cons_lb_left = enum(ti).transpose() #每个时段的机组出力求和 
cons_lb_right = np.sum(load_arr1, axis = 0) 

#机组出力约束 
cons_gl_left = enum(ci).transpose() 
cons_gl_right = deepcopy(pl) #本来就是分机组分时分段 

#潮流约束 
#需要处理时间（同样也需要identity） 
#ptl line_limit, ptdf, load_arr, ni, ti 
cons_ptl_right_min = line_limit['负传输容量'].values.reshape(-1)
cons_ptl_right_min = np.tile(cons_ptl_right_min, enum(ti).transpose().shape[0]).astype(float)
cons_ptl_right_max = line_limit['正传输容量'].values.reshape(-1) 
cons_ptl_right_max = np.tile(cons_ptl_right_max, enum(ti).transpose().shape[0]).astype(float) 

#潮流矩阵左边
ptdf_left = np.tile(PTDF.values[:, ni], (enum(ti).transpose().shape[0], 1)) #机组节点选择 
time_mask = np.repeat(enum(ti).transpose(), line_limit.shape[0], 0) #时间选择 
cons_ptl_left = ptdf_left * time_mask 

#潮流矩阵右边（负荷）
cons_ptl_right_load_mat = np.matmul(PTDF.values[:, 1:], load_arr1[1:]) # matmul(PTDF[线路，节点] ,[节点, 时间]) 

cons_ptl_right_load = np.zeros(cons_ptl_right_load_mat.shape[0]*cons_ptl_right_load_mat.shape[1])
for i in range(cons_ptl_right_load_mat.shape[1]): 
    cons_ptl_right_load[i*cons_ptl_right_load_mat.shape[0]:(i+1)*cons_ptl_right_load_mat.shape[0]] = cons_ptl_right_load_mat[:, i]

cons_ptl_right_min += cons_ptl_right_load 
cons_ptl_right_max += cons_ptl_right_load 

#新框架下有能力加入跨时态约束（爬坡约束）
ramp_right = ramp_limit['最大爬坡出力（每15分钟）'].values 
generator_enum = enum(gi).transpose() 
time_unique = np.unique(ti) #ti必须按顺序走，否则爬坡约束失效，数据层面给到的边界条件也需要按时间走，否则失效 

cons_rl_right_down = np.repeat(ramp_right, (time_unique.shape[0]-1))
cons_rl_right_up = deepcopy(cons_rl_right_down) 

cons_rl_left_down = np.zeros([generator_enum.shape[0]*(time_unique.shape[0]-1),generator_enum.shape[1]])

for g in range(generator_enum.shape[0]): 
    this_generator = generator_enum[g] 
    for t in range(1, time_unique.shape[0]): 
        prev_time = np.array(ti == time_unique[t-1]) 
        this_time = np.array(ti == time_unique[t]) 
        prev_g_pos = np.argmax(this_generator*prev_time) #锁定上一个时间段的机组g的位置 
        this_g_pos = np.argmax(this_generator*this_time) 
        cons_rl_left_down[g*(time_unique.shape[0]-1)+(t-1)] += this_generator*prev_time 
        cons_rl_left_down[g*(time_unique.shape[0]-1)+(t-1)] += -this_generator*this_time 

cons_rl_left_up = -deepcopy(cons_rl_left_down) 

Aeq = deepcopy(cons_lb_left) #负荷平衡 
beq = deepcopy(cons_lb_right) 

#所有约束都按le来做（潮流约束也不例外）
#顺序分别是出力约束（出力上限）、潮流约束（min、max）、爬坡约束（down、up） 

Ale = np.concatenate((cons_gl_left, #出力上限（下限按0）
                      -cons_ptl_left, #min 反向潮流 
                      cons_ptl_left, #max 正向潮流 
                      cons_rl_left_down, #down 下爬坡 
                      cons_rl_left_up, #up 上爬坡 
                      ), axis = 0) 

ble = np.concatenate([cons_gl_right, #出力上限
                      -cons_ptl_right_min, #min 反向潮流
                      cons_ptl_right_max, #max 正向潮流 
                      cons_rl_right_down, #down 下爬坡 
                      cons_rl_right_up, #up 上爬坡 
                      ]) 

#Age = deepcopy(cons_ptl_left) 
#bge = deepcopy(cons_ptl_right_min) 

Age = np.array([]) 
bge = np.array([]) 

bbl = np.ones_like(c).astype(float) 
bbu = 1 - bbl #这里就直接bbl了 

#差不多是那个数量级就行，数量级差太大可能会导致收敛失败 
init_guess = np.ones(c.shape[0])*100 

import time 
t0 = time.time()
model = Linear_Programming(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, verbose = True, init_guess = init_guess) 
model.solve() 
t1 = time.time() 
print(t1 - t0) 

#节点价格和影子价格 
#这里把eq放到最后，没有Age/bge所以最后一个就是SMP

gl_begin = 0 
gl_end = gl_begin + cons_gl_right.shape[0]

t_min_begin = deepcopy(gl_end)
t_min_end = t_min_begin + cons_ptl_right_min.shape[0]
t_max_begin = deepcopy(t_min_end) 
t_max_end = t_max_begin + cons_ptl_right_max.shape[0]

rl_down_begin = deepcopy(t_max_end) 
rl_down_end = rl_down_begin + cons_rl_right_down.shape[0] 
rl_up_begin = deepcopy(rl_down_end)
rl_up_end = rl_up_begin + cons_rl_right_up.shape[0] 

mu_gl = model.y[gl_begin:gl_end] 
tau_min = model.y[t_min_begin:t_min_end] 
tau_max = model.y[t_max_begin:t_max_end] 
rho_up = model.y[rl_down_begin:rl_down_end] 
rho_down = model.y[rl_up_begin:rl_up_end] 
SMP = model.y[rl_up_end:] 

PTDF1 = rearrange_distribution_factor(PTDF, line_list).transpose() 
PTDF1 = rearrange_distribution_factor(PTDF1, node_list).transpose().values 

gen_plan = model.x.reshape(time_unique.shape[0], -1) 

SMP = SMP.reshape(time_unique.shape[0], -1) 
mu_gl = mu_gl.reshape(time_unique.shape[0], -1) 

tau_min = tau_min.reshape(time_unique.shape[0], -1) 
tau_max = tau_max.reshape(time_unique.shape[0], -1) 

if rho_up.shape[0] > 0: 
    rho_up = rho_up.reshape(time_unique.shape[0]-1, -1) 
    rho_down = rho_down.reshape(time_unique.shape[0]-1, -1) 

#注意这里是加号。但实际上这个地方应该是个减号。这是由于上面我们把正潮流和负潮流都按≤0。因此τ≤0，节点价格求解的公式里面对于τ的正负号也要改。
LMP = np.tile(SMP, (1, len(node_list))) + tau_min @ PTDF1 + tau_max @ PTDF1 

report_gen_plan = pd.DataFrame(gen_plan, columns = gen_list, index = time_list) 
report_LMP = pd.DataFrame(LMP, columns = node_list, index = time_list) 

report_shadow_SMP = pd.DataFrame(SMP, columns = ['系统边际价格'], index = time_list) 
report_shadow_gl = pd.DataFrame(mu_gl, columns = gen_list, index = time_list) 
report_shadow_tau = pd.DataFrame(tau_max - tau_min, columns = line_list, index = time_list) 

report_gen_plan.columns.name = "机组出力计划" 
report_LMP.columns.name = "节点价格" 
report_shadow_SMP.columns.name = "系统边际价格" 
report_shadow_gl.columns.name = "出力上下限影子价格" 
report_shadow_tau.columns.name = "潮流约束影子价格" 

if rho_up.shape[0] > 0: 
    report_shadow_rho = pd.DataFrame(rho_up - rho_down, columns = gen_list, index = time_list[1:])  
    report_shadow_rho.columns.name = "爬坡约束影子价格" 

#ipynb输出 
display(report_gen_plan)  
display(report_LMP) 

writer = pd.ExcelWriter("LMP求解输出.xlsx") 
report_gen_plan.to_excel(writer, sheet_name = "机组出力计划") 
report_LMP.to_excel(writer, sheet_name = "节点价格") 
report_shadow_SMP.to_excel(writer, sheet_name = "系统边际价格") 
report_shadow_gl.to_excel(writer, sheet_name = "出力上下限影子价格") 
report_shadow_tau.to_excel(writer, sheet_name = "潮流约束影子价格") 

if rho_up.shape[0] > 0: 
    report_shadow_rho.to_excel(writer, sheet_name = "爬坡约束影子价格")  

writer.close() 