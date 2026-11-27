import numpy as np 
import pandas as pd 

#KCL定律下直流潮流的模型 
#Pnode = Ynode * θ # 这里Y其实就只有电纳B 
#Pline = Yline * θ 
#θ是两个节点之间的相位差 
#Y是导纳矩阵
#默认电压为1 
#Pnode是节点i注入功率到节点j的功率 
#Pline是节点i注入功率到线路l的潮流
#但需要计算全路径，因此 Pline = Yline * inv(Ynode) * Pnode 
#节点导纳矩阵：Ynode[i, j] = -yij （其中yij就是第k条连接节点i和j的）（Y[ij] 从i节点注入到j节点）（对称）
#节点导纳矩阵：Ynode[i, i] = sum(Ynode[i, j]) （KCL定律下的自导纳） 
#线路导纳矩阵：I[k] = y[k]*(V[i] - V[j]) （Y[kj] 第k条线路的节点j，初始节点=y，结束节点=-y）
#KCL定律推导节点导纳矩阵：(KCL是精确的，包含电导和电纳)
#Ii为注入电流，Iij为节点i的流到其他节点j的电流（j!=i）
#Ii = sum(Iij)，其中Iij = yij(Vi-Vj) （由导纳和电压差决定）
# = sum(yij) Vi + sum(-yij*Vj) 
# 那么变成矩阵之后，Yii = sum(yij)， Yij = -yij 
# I = Ynode V（其中I和V是向量）
# 电压标幺值 = 1 
# 如何从I = YV 推导出P = Yθ：
# S = VI*，I为共轭，因为这个是由 V = |V|e^(jθ)和 I = |I|e^(jφ)决定的 I* = |I| e^(-jφ) #注意相位角差 v(t) = |V| cos(wt + θ) #假设频率（w）是固定的，那么我们只看相位差就够了 
# 如果频率产生波动，那么上面的直流潮流模型就变得相当复杂了，比如倍频，比如频率差，比如转子摇摆方程等 
# （S= |V||I|e^(j(θ-φ))）分为实部和虚部（刚好是电压和电流的相位角差（会更好看一点））
# Y = G + jB （电导+电纳）电纳不影响幅值，只影响相位差 
# 代入后：
# S = ViI*i = Vi sum( (G[ij] - jB[ij]) Vj* ) 
# S = |Vi|e^(jθ[i]) sum( (G[ij] - jB[ij]) |Vj|e^(-jθ[j]) ) 
# S = sum[j](|Vi||Vj| e^(j(θ[i]-θ[j]) (G[ij] - jB[ij])) 
# 所以为什么会有相位角差，实际上是因为电压相位角和电流相位角之间的区别。根据KCL就成为了节点相位角和其他相位角注入到节点电流的相位角的加权 
# 这个变换直接把电压和电流的相位角差，变成了所有节点的加权相位角差，因为电流相位是由电压相位加权决定的。
# 继续推导：（电压标幺值 |Vi|= 1,|Vj|=1）
# S = sum[j] ( cos(θ[ij]) + j sin(θ[ij]) ) *(G[ij] - jB[ij])) 
# S = sum[j] (G[ij] cos(θ[ij]) + B[ij] sin(θ[ij]) ) + j (G[ij] sin(θ[ij]) - B[ij] cos(θ[ij])) 
# 其中 实部 = sum[j] (G[ij] cos(θ[ij]) + B[ij] sin(θ[ij]) )，假设相位角差比较小，cos(θij) = 1， sin(θij) = θij 且G比较小 = 0，B就是电纳 
# 一般我们说的Y[ij] = G[ij] + jB[ij]其实一般就指的是电纳 
# 在直流潮流计算当中，如果涉及到变压，那么电抗就得考虑变压器的变化 Xeff = k X，其中k就是变压器变比（如果有电阻，我们也要考虑电阻的影响（这里的PTDF计算就会变得复杂了）

# Ynode是singular matrix，标准做法是直接去除掉平衡节点行和列 
# Yline同理，减去平衡节点对应那一列（行是line，列是node）

Grid_df = pd.read_excel("支路数据导出-20240701140021162.xlsx", sheet_name = "Sheet2") 

cols = Grid_df.iloc[3] 

Grid_df = Grid_df.iloc[4:] 
Grid_df.columns = cols 

top_id = Grid_df.iloc[:,0] 
Line_LS = Grid_df.iloc[:,1] 
Line_limit = Grid_df.iloc[:,2] 
Line_resistance = Grid_df.iloc[:,3] 

Node_LS = np.unique(np.array(Grid_df.iloc[:,4:6]).reshape(-1)) 

平衡节点 = '节点03' 

Balance_arg = np.argmax(Node_LS == 平衡节点) 

node_admt = np.zeros([Node_LS.shape[0], Node_LS.shape[0]]) #节点导纳矩阵 admittance 
line_admt = np.zeros([Line_LS.shape[0], Node_LS.shape[0]]) #线路导纳矩阵 

#根据电网拓扑信息，计算导纳矩阵 
for i in range(Grid_df.shape[0]): 
    begin_node = np.argmax(Grid_df.iloc[i, 4] == Node_LS) 
    end_node = np.argmax(Grid_df.iloc[i, 5] == Node_LS) 

    line_admt[i, begin_node] = 1/Line_resistance.iloc[i] 
    line_admt[i, end_node] = -1/Line_resistance.iloc[i] 

    node_admt[begin_node, end_node] = -1/Line_resistance.iloc[i] 
    node_admt[end_node, begin_node] = -1/Line_resistance.iloc[i] 

#节点导纳矩阵的求和部分 
for i in range(node_admt.shape[0]): 
    node_admt[i, i] = -np.sum(node_admt[i]) 

#node_admt[Balance_arg, Balance_arg] = 0 #平衡节点置0，否则不可逆 
#减少一个维度 
node_admt1 = np.concatenate((node_admt[:Balance_arg], node_admt[Balance_arg+1:]), axis = 0)
node_admt2 = np.concatenate((node_admt1[:,:Balance_arg], node_admt1[:,Balance_arg+1:]), axis = 1)

line_admt1 = np.concatenate((line_admt[:,:Balance_arg], line_admt[:,Balance_arg+1:]), axis = 1)

#GSDF = np.matmul(line_admt, np.linalg.inv(node_admt)) #参考节点的那一列是0，因为是平衡节点 
#然后这里改成solve加速 
GSDF = np.linalg.solve(node_admt2.T, line_admt1.T).T 
#解读：GSDF[i, j] = 节点j增加1MW，平衡节点减少1MW，对于线路i传输功率的变化（i行是线路，j列是节点）
#如果有必要的话，需要在GSDF的平衡节点列，增加一列0 
GSDF1 = np.insert(GSDF, Balance_arg, 0, axis = 1) 

if __name__ == "__main__": 
    print(GSDF) 