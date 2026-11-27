import numpy as np
from copy import deepcopy 
import warnings

warnings.filterwarnings("ignore") 

#given augmented table, returns next step optimization 
#这里是用max法，和书里保持一致（2.5.5，P46）
def Simplex_Solve(A, b, c, select): 
    selectj = (1-select).astype(bool) 
    #print("A select", A[:, select]) 
    Pi_inv = np.linalg.inv(A[:, select]) #只要是线性独立的基，那么一定是可行的，所以这里省略feasibilty 
    xi = np.matmul(Pi_inv, b) #基解 
    #print("xi", xi) 
    alpha = np.matmul(Pi_inv, A[:, selectj]) 
    #如果左手边是identity矩阵，那么alpha其实就是beta 
    sigma = c[selectj] - np.matmul(c[select], alpha) 
    #print("alpha", alpha)
    #print("c", c[select]) 
    #print("cj", c[selectj]) 
    #print("sigma", sigma) 
    #print("A selectj", A[:, selectj]) 
    print(select)

    return select, xi, sigma, alpha, Pi_inv 

def Simplex_Sub(sigma, xi, alpha, select, mode = "max"): 
    selectj = (1-select).astype(bool) 
    
    sigma_select = np.ones(sigma.shape[0]).astype(bool) 
    
    for i in range(sigma_select.shape[0]): 
        if mode == "max": 
            max_sigma = np.max(sigma[sigma_select]) 
            sub_in_j = np.argmax(np.logical_and(sigma == max_sigma, sigma_select)) #换入基 
        elif mode == "min": 
            min_sigma = np.min(sigma[sigma_select]) 
            sub_in_j = np.argmax(np.logical_and(sigma == min_sigma, sigma_select)) #换入基 
        

        #print("alpha", alpha[:, sub_in_j]) 
        #if np.all(sigma <= 0): 
        #    min_sigma = np.max(sigma[sigma > -np.inf]) 
        #    sub_in_j = np.argmax(sigma == min_sigma) 

        theta = xi/alpha[:, sub_in_j] 
        #print(sigma_select) 
        #print("theta", theta)

        if np.all(theta[theta > 0] == np.inf): 
            sigma_select[sub_in_j] = False 
        else: 
            break 

    #print(sub_in_j, sub_out_i) 
    min_theta = np.min(theta[theta > 0]) 
    sub_out_i = np.argmax(theta == min_theta) #换出基 

    #换出基选择最小的那个，因为要确保其他分量都为正(x-θβ)>=0，是新的解，否则可能不符合边界要求
    #换出基必须大于0，否则负优化 
    #其实换出基如果存在一个小于0的值，可能就没有解了 

    #theta为无穷大的基也是不会被选择换出的，因为会存在零空间 

    #替换基向量，不打乱顺序 
    select1 = deepcopy(select) 
    
    for i in range(select.shape[0]): 
        if np.sum(select[:i+1]) == sub_out_i+1: 
            select1[i] = False 
            break 
    
    for i in range(selectj.shape[0]): 
        if np.sum(selectj[:i+1]) == sub_in_j+1: 
            select1[i] = True 
            break 

    select = deepcopy(select1) 
    #print(select) 

    return select 

def Dual_Simplex_Sub(sigma, xi, alpha, select, mode = "max"): 
    selectj = (1-select).astype(bool) 

    sub_out_i = np.argmin(xi) 
    
    theta = sigma/alpha[sub_out_i] 

    min_theta = np.min(theta[theta > 0])

    sub_in_j = np.argmax(theta == min_theta) 

    #替换基向量，不打乱顺序 
    select1 = deepcopy(select) 
    
    for i in range(select.shape[0]): 
        if np.sum(select[:i+1]) == sub_out_i+1: 
            select1[i] = False 
            break 
    
    for i in range(selectj.shape[0]): 
        if np.sum(selectj[:i+1]) == sub_in_j+1: 
            select1[i] = True 
            break 

    select = deepcopy(select1) 
    #print(select) 

    return select 

#中间步骤：添加变量扩充表，保证初始可行解 
def Add_var(c, Amain, Asub, M = 0, Avar = 1): 
    if Amain.shape[0] == 0: 
        return c, Amain, Asub 
    else: 
        c = np.concatenate((M*np.ones(Amain.shape[0]), c)) 
        Amain = np.concatenate((Avar*np.identity(Amain.shape[0]), Amain), 1) 
        for i in range(len(Asub)): 
            if Asub[i].shape[0] == 0: 
                pass 
            else: 
                #print(np.zeros([Asub[i].shape[0], Amain.shape[0]]).shape, Asub[i].shape)
                Asub[i] = np.concatenate((np.zeros([Asub[i].shape[0], Amain.shape[0]]), Asub[i]), 1) 
            
        return c, Amain, Asub 

#中间步骤：灵活添加条件（不等式不一定全部存在）
def conditional_concat(Amain, Asub): 
    if Amain.shape[0] == 0: 
        if Asub.shape[0] == 0: 
            return np.array([]) 
        else: 
            return Asub 
    else: 
        if Asub.shape[0] == 0: 
            return Amain 
        else: 
            return np.concatenate((Amain, Asub), 0) 

#检查可行性（单租）
def feasiblity_cond(A, x, b, cond = "<=", thres = 1E-10): 
    if cond == "<=" or cond == "<": 
        if np.all(b - np.matmul(A, x) >= -thres): 
            return True 
        else: 
            return False 
    
    if cond == ">=" or cond == ">": 
        if np.all(np.matmul(A, x) - b >= -thres): 
            return True 
        else: 
            return False 
    
    if cond == "=" or cond == "==":  
        if np.all(np.abs(np.matmul(A, x) - b) <= thres): 
            return True 
        else: 
            return False 
    
    if cond == "<>" or cond == "!=": 
        if np.all(np.abs(np.matmul(A, x)) >= thres): 
            return True 
        else:
            return False 

#检查可行性（全部）
def check_feasibility(x, A, b, conds = [">=", "=", "<=", "<=", ">="]): 
    feas = True 
    for i in range(len(A)): 
        if A[i].shape[0] == 0: 
            pass 
        else: 
            feas = feasiblity_cond(A[i], x, b[i], conds[i]) 
            #print(conds[i], feas) 
            if feas == False: 
                break  
    
    return feas 

def get_dual(c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl): #对偶问题 

    sgn_con_original = np.array([]) #原问题的约束 
    sgn_bnd_original = np.zeros(c.shape[0]) #原问题的bound 

    A_dual = np.array([]) 
    c_dual = np.array([])
    A_dual = conditional_concat(A_dual, Age) 
    c_dual = np.concatenate((c_dual, bge))  
    sgn_con_original = np.concatenate((sgn_con_original, 1*np.ones(Age.shape[0]))) 

    A_dual = conditional_concat(A_dual, Aeq) 
    c_dual = np.concatenate((c_dual, beq))  
    sgn_con_original = np.concatenate((sgn_con_original, 0*np.ones(Aeq.shape[0]))) 

    A_dual = conditional_concat(A_dual, Ale) 
    c_dual = np.concatenate((c_dual, ble))  
    sgn_con_original = np.concatenate((sgn_con_original, -1*np.ones(Ale.shape[0]))) 

    for i in range(Abu.shape[0]): #bound upper 
        sgn_bnd_original[np.argmax(Abu[i])] = 1 

    for i in range(Abl.shape[0]): # >=0 -> <= bound lower
        sgn_bnd_original[np.argmax(Abl[i])] = -1 

    A_dual = A_dual.transpose() 

    Age_dual = A_dual[sgn_bnd_original == 1] 
    if Age_dual.shape[0] == 0: 
        Age_dual = np.array([]) 
    bge_dual = c[sgn_bnd_original == 1] 

    Aeq_dual = A_dual[sgn_bnd_original == 0] 
    if Aeq_dual.shape[0] == 0: 
        Aeq_dual = np.array([])
    beq_dual = c[sgn_bnd_original == 0] 

    Ale_dual = A_dual[sgn_bnd_original == -1] 
    if Ale_dual.shape[0] == 0: 
        Ale_dual = np.array([]) 
    ble_dual = c[sgn_bnd_original == -1] 

    Abu_dual = np.array([])
    Abl_dual = np.array([]) 

    for i in range(sgn_con_original.shape[0]): 
        if sgn_con_original[i] == 1: 
            temp = np.zeros([1, c_dual.shape[0]]) 
            temp[0, i] = 1 
            Abl_dual = conditional_concat(Abl_dual, temp) 

        if sgn_con_original[i] == -1: 
            temp = np.zeros([1, c_dual.shape[0]]) 
            temp[0, i] = 1 
            Abu_dual = conditional_concat(Abu_dual, temp) 

    bbu_dual = np.zeros(Abu_dual.shape[0])
    bbl_dual = np.zeros(Abl_dual.shape[0]) 

    return c_dual, Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual, bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual 

class Simplex_Algorithm(): 
    def __init__(self, c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl, M = 1E6, mode = "max"):
        self.c = c 
        self.Age = Age
        self.Aeq = Aeq 
        self.Ale = Ale 
        self.Abu = Abu
        self.Abl = Abl
        self.bge = bge
        self.beq = beq
        self.ble = ble
        self.bbu = bbu 
        self.bbl = bbl 
        self.mode = mode
        if self.mode == "max": 
            self.M = -M 
        elif self.mode == "min": 
            self.M = M 

        self.sgn_bound = np.sum(self.Abl, 0) - np.sum(self.Abu, 0) 
        self.dup_vars = np.arange(self.c.shape[0]) #无约束变量要拆分成两个 
        self.dup_subtract = np.ones(self.c.shape[0])

        self.c1 = deepcopy(self.c) 
        self.Age1 = deepcopy(self.Age) 
        self.bge1 = deepcopy(self.bge) 
        self.Aeq1 = deepcopy(self.Aeq) 
        self.beq1 = deepcopy(self.beq) 
        self.Ale1 = deepcopy(self.Ale) 
        self.ble1 = deepcopy(self.ble) 
        self.Abu1 = deepcopy(self.Abu) 
        self.bbu1 = deepcopy(self.bbu) 
        self.Abl1 = deepcopy(self.Abl) 
        self.bbl1 = deepcopy(self.bbl) 
        
        if self.mode == "max": 
            if self.Abu.shape[0] > 0: # <= 0的变量要变成>= 
                for i in range(self.Abu.shape[1]): 
                    if np.sum(self.Abu, 0)[i] == 1: 
                        self.c1[i] = -self.c1[i] 
                        if self.Age1.shape[0] > 0: 
                            self.Age1[:, i] = -self.Age1[:, i] 
                        if self.Aeq1.shape[0] > 0: 
                            self.Aeq1[:, i] = -self.Aeq1[:, i] 
                        if self.Ale1.shape[0] > 0: 
                            self.Ale1[:, i] = -self.Ale1[:, i] 

        elif self.mode == "min": 
            if self.Abl.shape[0] > 0: # <= 0的变量要变成>= 
                for i in range(self.Abl.shape[1]): 
                    if np.sum(self.Abl, 0)[i] == 1: 
                        self.c1[i] = -self.c1[i] 
                        if self.Age1.shape[0] > 0: 
                            self.Age1[:, i] = -self.Age1[:, i] 
                        if self.Aeq1.shape[0] > 0: 
                            self.Aeq1[:, i] = -self.Aeq1[:, i] 
                        if self.Ale1.shape[0] > 0: 
                            self.Ale1[:, i] = -self.Ale1[:, i] 

        self.Abf = np.array([]) #无约束变量需要拆分成两个变量 
        for i in range(self.sgn_bound.shape[0]): 
            if self.sgn_bound[-1-i] == 0: 
                self.dup_vars = np.insert(self.dup_vars, -i, self.dup_vars[-1-i]) 
                self.dup_subtract = np.insert(self.dup_subtract, -i, -self.dup_subtract[-1-i]) 
                self.c1 = np.insert(self.c1, -i, -self.c1[-1-i]) 
                if self.Age1.shape[0] > 0: 
                    self.Age1 = np.insert(self.Age1, -i, -self.Age1[:, -1-i], axis = 1) 
                if self.Aeq1.shape[0] > 0: 
                    self.Aeq1 = np.insert(self.Aeq1, -i, -self.Aeq1[:, -1-i], axis = 1) 
                if self.Ale1.shape[0] > 0: 
                    self.Ale1 = np.insert(self.Ale1, -i, -self.Ale1[:, -1-i], axis = 1) 
                
                if self.Abu1.shape[0] > 0: 
                    self.Abu1 = np.insert(self.Abu1, -i, -self.Abu1[:, -1-i], axis = 1) 

                if self.Abl1.shape[0] > 0: 
                    self.Abl1 = np.insert(self.Abl1, -i, -self.Abl1[:, -1-i], axis = 1) 
                    temp = np.zeros([2, self.Abl1.shape[1]])
                    temp[0, -2-i] = 1 
                    temp[1, -1-i] = 1 
                    self.Abl1 = np.concatenate((self.Abl1, temp), 0) 
                    self.bbl1 = np.concatenate((self.bbl1, np.zeros(2))) 

        self.original_n = self.c.shape[0] 

        if self.mode == "max": 
            #ge 
            self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1], 0, -1) #剩余变量 
            self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1], self.M, 1) #人工变量
            
            """
            #if self.Age1.shape[0] > 0: 
                temp = np.identity(2*self.Age1.shape[0]) 
                temp_b = np.zeros(temp.shape[0])
                temp1 = np.zeros([temp.shape[0], self.Age1.shape[1]-temp.shape[0]]) 
                temp = np.concatenate((temp, temp1), 1) 
                if self.Abl1.shape[0] > 0: 
                    self.Abl1 = np.concatenate((self.Abl1, temp), 0) 
                    self.bbl1 = np.concatenate((self.bbl1, temp_b)) 
                else: 
                    self.Abl1 = temp 
                    self.bbl1 = temp 
            """

            #eq 
            self.c1, self.Aeq1, [self.Age1, self.Ale1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Aeq1, [self.Age1, self.Ale1, self.Abu1, self.Abl1], self.M, 1) #人工变量 

            #le 
            self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1], 0, 1) #松弛变量 

        elif self.mode == "min": 
            #le 
            self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1], self.M, 1) #松弛变量 
            self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Ale1, [self.Age1, self.Aeq1, self.Abu1, self.Abl1], 0, -1) #松弛变量 

            #eq 
            self.c1, self.Aeq1, [self.Age1, self.Ale1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Aeq1, [self.Age1, self.Ale1, self.Abu1, self.Abl1], self.M, 1) #人工变量 

            #ge 
            self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1] = Add_var(self.c1, self.Age1, [self.Aeq1, self.Ale1, self.Abu1, self.Abl1], 0, 1) #剩余变量

        #bu 
        #self.c1, self.Abu1, [self.Age1, self.Aeq1, self.Ale1, self.Abl1] = Add_var(self.c1, self.Abu1, [self.Age1, self.Aeq1, self.Ale1, self.Abl1], 0, -1) #松弛变量 

        #bl 
        #self.c1, self.Abl1, [self.Age1, self.Aeq1, self.Ale1, self.Abu1] = Add_var(self.c1, self.Abl1, [self.Age1, self.Aeq1, self.Ale1, self.Abu1], 0, -1) #松弛变量 


        self.A1 = np.array([]) 
        self.b1 = np.array([]) 
        self.A1 = conditional_concat(self.A1, self.Age1) 
        self.A1 = conditional_concat(self.A1, self.Aeq1) 
        self.A1 = conditional_concat(self.A1, self.Ale1) 
        #self.A1 = conditional_concat(self.A1, self.Abu1) 
        #self.A1 = conditional_concat(self.A1, self.Abl1) 
        self.b1 = conditional_concat(self.b1, self.bge1) 
        self.b1 = conditional_concat(self.b1, self.beq1) 
        self.b1 = conditional_concat(self.b1, self.ble1) 
        #self.b1 = conditional_concat(self.b1, self.bbu1) 
        #self.b1 = conditional_concat(self.b1, self.bbl1) 

        print(self.A1) 
        print(self.b1)
        print(self.c1)

        select = np.zeros(self.A1.shape[1]) 
        select[:self.A1.shape[0]] = 1 
        select = select.astype(bool) 
        
        for _ in range(3*self.A1.shape[1]): 
            select, xi, sigma, alpha, Pi_inv = Simplex_Solve(self.A1, self.b1, self.c1, select) 
            self.xslack = np.zeros(self.c1.shape[0]) 
            self.xslack[select] = xi 

            #先对无约束求和 
            temp_xi = self.xslack[-self.dup_vars.shape[0]:] 
            self.xi = np.zeros(self.c.shape[0])
            for i in range(self.c.shape[0]): 
                self.xi[i] = np.dot(temp_xi, self.dup_subtract*(self.dup_vars == i)) 

            print("x", self.xslack) 

            if self.Abu.shape[0] > 0: 
                for i in range(self.Abu.shape[1]): 
                    if self.Abu[0, i] == 1:
                        self.xi[i] = -self.xi[i] 

            finish = False 
            if self.mode == "max": 
                cond = np.all(sigma <= 0)
            elif self.mode == "min": 
                cond = np.all(sigma >= 0)

            if cond: #可能是无穷多个解（这个需要注意辨别）
                #全部为0的基是不会被换入的，因为有无穷多个解，直接break了 
                #辨别有界解和无界解 

                self.res = np.matmul(self.c, self.xi) 
                self.feasibility = check_feasibility(self.xi, [self.Age, self.Aeq, self.Ale, self.Abu, self.Abl], [self.bge, self.beq, self.ble, self.bbu, self.bbl])

                if np.all(self.xslack >= 0): 
                    finish = True 
                    break 
                else: 
                    select = Dual_Simplex_Sub(sigma, xi, alpha, select, mode = self.mode)
                    #另一种情况是，解的值和最优解一致，因此sigma <= 0，但这个解是infeasible的，需要替换成那个feasible的那个

            else: 
                select = Simplex_Sub(sigma, xi, alpha, select, mode = self.mode)

        self.shadow = np.matmul(self.c1[select], Pi_inv) 
        self.res = np.matmul(self.c, self.xi) 
        self.feasibility = check_feasibility(self.xi, [self.Age, self.Aeq, self.Ale, self.Abu, self.Abl], [self.bge, self.beq, self.ble, self.bbu, self.bbl])

if __name__ == "__main__": 
    """ 

    #Demo1 运筹学第4版例2-1
    c = np.array([-2, -3]) 

    Aub = np.array([[1, 2], [4, 0], [0, 4], [-1, 0], [0, -1]]) 
    bub = np.array([8, 16, 12, 0, 0]) 

    Aeq = np.array([])
    beq = np.array([])

    #"""


    """ 
    #Demo2 部分不等式变成等式约束 
    c = np.array([-2, -3, 0, 0, 0]) 

    #Aub = np.array([[-1, 0, 0, 0, 0], [0, -1, 0, 0, 0], [0, 0, -1, 0, 0]]) 
    #bub = np.array([0, 0, 0])  

    #Aeq = np.array([[1, 2, 1, 0, 0], [4, 0, 0, 1, 0], [0, 4, 0, 0, 1]]) 
    #beq = np.array([8, 16, 12])

    #一开始的构造和原来的答案不一样，主要是因为初始基的解不可行，因此最好的方法是初始基就是单位矩阵，那么一定可行
    #这里建议是在等式上面也加上松弛变量，到最后，由于这个松弛变量不影响约束，也不影响目标函数，到最后松弛变量=0 
    #也就是说，结果应和原问题是一致的
    #但这么做的好处在于初始基解是可行的 

    Aub = np.array([[1, 2, 1, 0, 0], [4, 0, 0, 1, 0], [0, 4, 0, 0, 1], [-1, 0, 0, 0, 0], [0, -1, 0, 0, 0], [0, 0, -1, 0, 0]]) 
    bub = np.array([8, 16, 12, 0, 0, 0])  

    Aeq = np.array([])
    beq = np.array([])
    #""" 

    """ 
    #Demo3 不等式变等式约束 大M法
    M = 10 
    c = np.array([M, -2, -3]) 

    Aub = np.array([[0, 4, 0], [0, 0, 4], [0, -1, 0], [0, 0, -1]])
    bub = np.array([16, 12, 0, 0]) 

    Aeq = np.array([[1, 1, 2]]) 
    beq = np.array([8]) 

    #"""
    """
    #Demo 1-3 
    #初始化 
    if Aub.shape[0] > 0: 
        Aslack = np.concatenate((np.identity(Aub.shape[0]), Aub), 1)
    else: 
        Aslack = Aub 

    cslack = np.concatenate((np.zeros(Aub.shape[0]), c)) 
    bslack = bub 
    if Aeq.shape[0] == 0: 
        pass 
    else: 
        #把等式条件也加上 
        Aeq = np.concatenate((np.zeros([Aeq.shape[0], Aub.shape[0]]), Aeq), 1) 
        if Aslack.shape[0] == 0: 
            Aslack = Aeq
            bslack = beq 
        else: 
            Aslack = np.concatenate((Aslack, Aeq), axis = 0) 
            bslack = np.concatenate((bslack, beq)) 

    select = np.zeros(cslack.shape[0], dtype = bool) 
    select[:bslack.shape[0]] = True 
    """

    #construct augmented table
    #default: min
    #inequalities: add slack variable 
    #greater than or equal to: add M variable 

    #"""
    #还需要再写一个Dual Sub（另一种替换方式）
    #出现一个问题是：所有检验数小于等于0，但b存在负数（在max的设定下）

    #3.6，P74（87/374）
    #https://www.bilibili.com/read/cv5735069/ 

    #确定替换出去的那一列后，确保检验数/theta >0，最小的那个值即可（防止解出现负数）

    #Demo 4 运筹学第4版，例2-8 
    c = np.array([-3, 1, 1]) #min 

    Age = np.array([[-4, 1, 2]])
    bge = np.array([3]) 

    Aeq = np.array([[-2, 0, 1]]) 
    beq = np.array([1]) 

    #原问题非0的边界建议放在less equal里面，这样不影响对偶结果（因为要确保KKT里面的conditional slackness）

    Ale = np.array([[1, -2, 1]]) 
    ble = np.array([11]) 

    #bound条件加松弛变量，但不加M变量 
    Abu = np.array([]) 
    bbu = np.array([]) 

    Abl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    bbl = np.array([0, 0, 0])

    #""" 
    """ 
    #Demo 5 运筹学第4版，例2-1重做 
    c = np.array([-2, -3])

    Age = np.array([])
    bge = np.array([])
    Aeq = np.array([])
    beq = np.array([])
    Ale = np.array([[1, 2], [4, 0], [0, 4]])
    ble = np.array([8, 16, 12])

    Abu = np.array([]) 
    bbu = np.array([]) 
    Abl = np.array([[1, 0], [0, 1]])
    bbl = np.array([0, 0])

    #""" 

    """ 
    #Demo 6 例3-3 
    c = np.array([2, 3, -5, 1]) #min 
    Age = np.array([[1, 1, -3, 1]]) 
    bge = np.array([5])
    Aeq = np.array([[0, 1, 1, 1]])
    beq = np.array([6])
    Ale = np.array([[2, 0, 2, -1]]) 
    ble = np.array([4]) 

    Abu = np.array([[1, 0, 0, 0]])
    bbu = np.array([0])

    Abl = np.array([[0, 1, 0, 0], [0, 0, 1, 0]])
    bbl = np.array([0])

    #"""

    model = Simplex_Algorithm(-c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl) 

    print("result") 
    print(model.xslack) 
    print(model.shadow) 
    print(model.res) 
    print(model.feasibility) 

    c_dual, Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual, bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual = get_dual(c, Age, Aeq, Ale, Abu, Abl, bge, beq, ble, bbu, bbl)
    print(check_feasibility(-model.shadow, [Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual], [bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual])) 

    print("Dual opt") 
    model_dual = Simplex_Algorithm(c_dual, Age_dual, Aeq_dual, Ale_dual, Abu_dual, Abl_dual, bge_dual, beq_dual, ble_dual, bbu_dual, bbl_dual) 

    print("result") 
    print(model_dual.xslack) 
    print(model_dual.shadow) 
    print(model_dual.res) 
    print(model_dual.feasibility)  