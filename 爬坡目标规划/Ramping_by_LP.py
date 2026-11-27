import sys
sys.path.append("../") 
from LP_PDIPM_H import Linear_Programming 

import os 
import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from copy import deepcopy 
import time 

data_path = "./数据/"
f = os.listdir(data_path) 
df = pd.read_excel(data_path + f[0], index_col = 0)

ramp_ratio = 0.8/100 #每分钟
capacity = 660 

dQ = capacity*ramp_ratio*60*24/96 
P_max = 1500 

Q_raw = df['无爬坡'].values.reshape(-1) 
price = df['价格'].values.reshape(-1) 

#0-96 d+, 96-192 d-, 192-288 Qt 

#c = np.concatenate((np.ones_like(price), np.ones_like(price), np.zeros_like(price))) 
c = np.concatenate((price+1, price+1, np.zeros_like(price))) #权重里面似乎不能有0，不然会收敛失败，所以这里建议加一个偏置权重 

#负荷平衡约束（爬坡约束+偏差=无爬坡约束）
Aeq = np.concatenate((np.identity(price.shape[0]), -np.identity(price.shape[0]), np.identity(price.shape[0])), axis = 1)
beq = Q_raw 

#爬坡约束，这里我们用roll来做，更直观 
#下爬坡（1, -1） (Q(t+1) >= Q(t) - dQ ==> Q(t) - Q(t+1) <= dQ) 
ramp0 = np.zeros([1, price.shape[0]]) 
ramp0[0, 0] = 1 
ramp0[0, 1] = -1 

ramp_down = deepcopy(ramp0) 
for i in range(1, price.shape[0] - 1): #时序的约束 
    ramp_down = np.concatenate((ramp_down, np.roll(ramp0, i, axis = 1))) 

A_ramp_down_full = np.concatenate((np.zeros_like(ramp_down), np.zeros_like(ramp_down), ramp_down), axis = 1) 
b_ramp_down_full = np.ones(A_ramp_down_full.shape[0])*dQ 

#上爬坡（-1, 1）
A_ramp_up_full = -deepcopy(A_ramp_down_full) 
b_ramp_up_full = deepcopy(b_ramp_down_full) 

Ale = np.concatenate((A_ramp_down_full, A_ramp_up_full), axis = 0) 
ble = np.concatenate((b_ramp_down_full, b_ramp_up_full)) 

Age = np.array([]) 
bge = np.array([]) 

bbl = np.ones_like(c) 
bbu = 1 - bbl 

init_guess = np.ones(96) #deepcopy(Q_raw) 

t0 = time.time() 
model = Linear_Programming(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, verbose = True, init_guess = init_guess) 
model.solve() 
t1 = time.time() 

plt.figure() 
plt.plot(df['无爬坡'], label = "unconstrained")
plt.plot(df['真实值'], label = "real")
plt.plot(model.x[192:], label = "LP-solution") 
plt.legend() 

print("Time: {:.2f}s".format(t1-t0)) 

#print(model.x[192:] - df['爬坡模拟'].values) 
print(model.z) 