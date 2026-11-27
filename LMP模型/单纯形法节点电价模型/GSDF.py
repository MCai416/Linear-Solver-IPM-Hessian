import numpy as np 
import pandas as pd 

#https://blog.sciencenet.cn/home.php?mod=space&uid=3189881&do=blog&id=1336638 

Grid_df = pd.read_excel("GSDF文件/支路数据导出-20240701140021162.xlsx", sheet_name = "Sheet1") 

cols = Grid_df.iloc[3]

Grid_df = Grid_df.iloc[4:] 
Grid_df.columns = cols 

top_id = Grid_df.iloc[:,0]
Line_LS = Grid_df.iloc[:,1]
Line_limit = Grid_df.iloc[:,2] 
Line_resistance = Grid_df.iloc[:,3] 

Node_LS = np.unique(np.array(Grid_df.iloc[:,4:6]).reshape(-1)) 

平衡节点 = '节点01' 

Balance_arg = np.argmax(Node_LS == 平衡节点) 

node_admt = np.zeros([Node_LS.shape[0], Node_LS.shape[0]]) #节点导纳矩阵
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

node_admt[Balance_arg, Balance_arg] = 0 #平衡节点置0，否则不可逆 

GSDF = np.matmul(line_admt, np.linalg.inv(node_admt)) #参考节点的那一列是0，因为是平衡节点 
print(GSDF) 