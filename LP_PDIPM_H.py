import numpy as np 
from copy import deepcopy 
import warnings 

warnings.filterwarnings("ignore") 

#Primal-Dual Interior Point Method 
#我们先把不等式变为等式，完了之后再测 

"""
总的来说，interior point method一共有三种计算方法，其中一种是Karmarkar
另外两种叫做Barrier method
这里试了两种Log barrier method
问题是vanilla的barrier method收敛不稳定，主要原因是初始值不一定是可行的
而不可行会导致log里面出现负值，导致求偏导数的时候出错dlog(-x)/dx != dlog(x)/dx|x < 0
前者出错，后者也是错的 
但Primal-dual设置初始值x>0就行了，这是因为primal-dual的barrier就是log(x)，x>0
所以primal-dual能够保证收敛。
但由于计算精度的原因，导致primal-dual的迭代次数还是较多。
并且IPM的矩阵往往要比单纯形法的更大（4倍）
但primal-dual在复杂度增加时优势更明显 
但理论上随着问题复杂度增加，单纯形法的计算时间就会指数级增加
而barrier的计算时间只是多项式（似乎是O(sqrt(n))但应用过程中好像是O(log(n)))

并且primal-dual可以一口气计算原问题和对偶问题解，而单纯形法似乎会收敛到infeasible的解
有些时候单纯形法甚至不收敛 
并且单纯形法出现问题的时候需要进入对偶单纯形法，实现起来比较复杂。
总的来说primal-dual法目前是最好的求解线性规划的算法了。
"""

#检查可行性
def feasiblity_cond(A, x, b, cond = "<=", thres = 1E-10): 
    if cond == "<=" or cond == "<": 
        #print("feas", b - np.matmul(A, x), -thres)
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

#添加slack变量
def add_slack(M, sgn, c, bbl, bbu, A, *args): 
    #M代指大M法里面的c里面的coefficient
    #sgn是A的方向 
    #args里面是均需要添加变量的A
    #如果A的形状大于1，则append的是M的矩阵 
    c = np.append(c, np.ones(A.shape[0])*M) 
    bbl = np.append(bbl, np.ones(A.shape[0])) #新添加的slack变量必须>=0 
    bbu = np.append(bbu, np.zeros(A.shape[0])) 
    A_slack = np.identity(A.shape[0])*sgn 
    A = np.concatenate((A, A_slack), axis = 1) #A固定添加identity matrix 

    arglist = [] 
    if len(args) > 0: 
        for B in args: 
            B_slack = np.zeros([B.shape[0], A.shape[0]]) #其他的约束全部按0 
            B = np.concatenate((B, B_slack), axis = 1) 
            arglist.append(B) 

    return c, bbl, bbu, A, arglist 

#标准化问题 
def standardize_formulation(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, mode = "min"): 
    le0 = False
    eq0 = False 
    ge0 = False 

    if Ale.shape[0] == 0: 
        le0 = True #指示没有Ale 
        Ale = np.zeros_like(c).reshape(1, -1) #placeholder 

    if Aeq.shape[0] == 0: 
        eq0 = True #指示没有Aeq 
        Aeq = np.zeros_like(c).reshape(1, -1) #placeholder 

    if Age.shape[0] == 0: 
        ge0 = True #指示没有Age 
        Age = np.zeros_like(c).reshape(1, -1) #placeholder 

    #print(le0, eq0, ge0) 
    #print(Age, Aeq) 

    if le0 == False:
        c, bbl, bbu, Ale, [Age, Aeq] = add_slack(0, 1, c, bbl, bbu, Ale, Age, Aeq) 
    
    if ge0 == False: 
        c, bbl, bbu, Age, [Ale, Aeq] = add_slack(0, -1, c, bbl, bbu, Age, Ale, Aeq) 

    #记录constraint的位置，顺序：<=, ==, >= 
    cons_le = np.array([])
    cons_eq = np.array([]) 
    cons_ge = np.array([]) 
    
    if le0 == False: 
        cons_le = np.append(cons_le, np.ones(Ale.shape[0])) 
        cons_eq = np.append(cons_eq, np.zeros(Ale.shape[0]))
        cons_ge = np.append(cons_ge, np.zeros(Ale.shape[0]))

    if eq0 == False: 
        cons_le = np.append(cons_le, np.zeros(Aeq.shape[0])) 
        cons_eq = np.append(cons_eq, np.ones(Aeq.shape[0])) 
        cons_ge = np.append(cons_ge, np.zeros(Aeq.shape[0])) 

    if ge0 == False: 
        cons_le = np.append(cons_le, np.zeros(Age.shape[0])) 
        cons_eq = np.append(cons_eq, np.zeros(Age.shape[0])) 
        cons_ge = np.append(cons_ge, np.ones(Aeq.shape[0])) 

    A = np.zeros_like(c).reshape(1, -1) 
    b = np.zeros([1]) 

    if le0 == False:
        A = np.concatenate((A, Ale), axis = 0) 
        b = np.concatenate((b, ble)) 

    if eq0 == False: 
        A = np.concatenate((A, Aeq), axis = 0) 
        b = np.concatenate((b, beq)) 

    if ge0 == False: 
        A = np.concatenate((A, Age), axis = 0) 
        b = np.concatenate((b, bge)) 
    
    A = A[1:] 
    b = b[1:] 

    c[bbu.astype(bool)] = -c[bbu.astype(bool)]
    A[:, bbu.astype(bool)] = -A[:, bbu.astype(bool)] 

    #无约束变量：这里加上一个unbounded variables 
    ub_index = np.arange(c.shape[0]) #这样子可以知道是谁跟谁 
    
    ub = np.array(1 - bbu - bbl).astype(bool)
    if np.any(ub): 
        for i in range(ub.shape[0]): 
            if ub[i]: 
                ub_index = np.append(ub_index, ub_index[i]) 
                c = np.append(c, -c[i]) 
                A = np.concatenate((A, -A[:,i].reshape(-1, 1)), axis = 1) 

    if mode.upper() == "MAX": 
        c = -c 
        A = -A 
        b = -b 

    return c, A, b, bbl, bbu, cons_le, cons_eq, cons_ge, ub_index 

def IP_lagrangian(c, A, b, x, y, t): 
    return np.dot(c.transpose(), x) + np.dot(y.transpose(), np.matmul(A, x) - b) - np.sum(np.log(x))/t 

def IP_jacobian(c, A, b, x, y, s, t): 
    e = np.ones(x.shape[0]) 
    n_x = c.shape[0] 
    n_y = b.shape[0] 
    rank = n_y+2*n_x 

    J = np.zeros(rank) 
    J[:n_y] = np.matmul(A, x) - b 
    J[n_y:n_y+n_x] = np.matmul(A.transpose(), y) + s - c 
    J[n_y+n_x:] = np.matmul(np.diag(x*s), e) - e/t  

    return J 

def primal_dual(c, A, b, x, y, s, t, a0 = 1): 
    #https://www.maths.ed.ac.uk/hall/NATCOR_2014/IPMforLP.pdf 
    #BFGS可能不太稳定，这里为了稳定性还是直接求Hess inv更好一点
    #主要是因为可能梯度更新一下子过大的话，会导致跳出可行域。但Hess inv基本能保证在可行域内
    n_x = c.shape[0] 
    n_y = b.shape[0] 
    rank = n_y+2*n_x 
    H = np.zeros([rank, rank]) 

    H[:n_y, :n_x] = deepcopy(A) 
    H[n_y:n_y+n_x, n_x:n_x+n_y] = deepcopy(A.transpose()) 
    H[n_y:n_y+n_x, n_x+n_y:] = deepcopy(np.identity(n_x)) 
    H[n_y+n_x:,:n_x] = deepcopy(np.diag(s)) 
    H[n_y+n_x:,n_x+n_y:] = deepcopy(np.diag(x)) 
    
    J = IP_jacobian(c, A, b, x, y, s, t) 
    
    #D = np.matmul(np.linalg.inv(H), J)  # 不推荐
    D = np.linalg.solve(H, J)           # 推荐 

    r_x = x/D[:n_x] 
    r_l = np.append(y, s)/D[n_x:] 
    #print(x) 
    #print(r_x) 
    a_x = np.max([0, np.min([1, np.min([r_x[r_x > 0]])])]) 
    a_l = np.max([0, np.min([1, np.min([r_l[r_l > 0]])])]) 
    #print(D) 
    #print(a_x) 
    #print(a_l) 
    x1 = x - a0*a_x*D[:n_x]
    y1 = y - a0*a_l*D[n_x:n_x+n_y] 
    s1 = s - a0*a_l*D[n_x+n_y:] 

    return x1, y1, s1 

class LIP(): 
    def __init__(self, c, A, b, t = 1, sigma_ = 10, prec = 1E-6, max_iter = 1000, verbose = False, **kwargs): 
        #简单模型：min cx s.t. Ax = b, x >= 0 
        #通过Linear_Programming来换算成标准模型 

        self.c = c 
        self.A = A 
        self.b = b 
        self.t = t 
        self.sigma_ = sigma_ 
        self.prec = prec 
        self.max_iter = max_iter 
        self.verbose = verbose

        #初始化guess 
        try: 
            self.x = kwargs['init_guess'] 
        except: 
            self.x = np.ones(self.c.shape[0]) 

        #print(self.x)

        self.s = np.ones(self.x.shape[0])*np.average(self.x)
        self.y = np.ones(self.b.shape[0])*np.average(self.x) 

    def solve(self):
        for _ in range(self.max_iter): 
            #print(_) 
            prev_x = deepcopy(self.x) 
            prev_y = deepcopy(self.y) 
            prev_s = deepcopy(self.s) 
            self.x, self.y, self.s = primal_dual(self.c, self.A, self.b, self.x, self.y, self.s, self.t) 
            self.t = self.t*self.sigma_ 

            #收敛条件 
            if np.max(np.abs(np.concatenate((self.x, self.y, self.s)) - np.concatenate((prev_x, prev_y, prev_s)))) < self.prec: 
                self.iter = _+1 
                self.x = np.round(self.x, int(-np.log10(self.prec)))
                self.y = np.round(self.y, int(-np.log10(self.prec)))
                self.s = np.round(self.s, int(-np.log10(self.prec))) 
                if self.verbose: 
                    print("Converged at iter: {}".format(self.iter)) 
                break 
            
            if _ == self.max_iter-1: 
                print("Failed to converge at max_iter {}".format(self.max_iter)) 

class Linear_Programming(): 
    def __init__(self, c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, mode = "min", verbose = False, **kwargs): 
        self.mode = mode #最大、最小 
        self.verbose = verbose 
        #原值备份 
        self.raw_c = c #主问题problem 
        self.raw_Ale = Ale #<=约束
        self.raw_Aeq = Aeq #==约束 
        self.raw_Age = Age #>=约束 

        self.raw_ble = ble #<=约束的值 
        self.raw_beq = beq #>=约束的值 
        self.raw_bge = bge #==约束的值 

        self.raw_bbl = bbl #x>=0 
        self.raw_bbu = bbu #x<=0 

        try: 
            self.vanilla_init_guess = kwargs['init_guess'] 
        except: 
            self.vanilla_init_guess = np.ones_like(self.raw_c) 

        #标准化问题 
        self.std_c, self.std_A, self.std_b, self.std_bbl, self.std_bbu, self.cons_le, self.cons_eq, self.cons_ge, self.ub_index = standardize_formulation(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, mode = mode) 

        self.init_guess = np.zeros_like(self.std_c) 
        self.init_guess[:self.vanilla_init_guess.shape[0]] = deepcopy(self.vanilla_init_guess)
        self.init_guess[self.vanilla_init_guess.shape[0]:] = np.average(self.vanilla_init_guess) 

        #调用LIP 
        self.model = LIP(self.std_c, self.std_A, self.std_b, verbose = verbose, init_guess = self.init_guess)  
    
    def solve(self): 
        self.model.solve() 

        self.std_x = self.model.x #原问题变量 
        self.std_y = self.model.y #对偶变量、影子价格 
        self.std_s = self.model.s #对偶问题松弛变量 

        self.y = deepcopy(self.std_y) 
        self.x = np.zeros_like(self.raw_c) 
        for i in range(self.raw_c.shape[0]): 
            self.x[i] = np.sum(self.std_x[self.ub_index == i]) 
            if bool(self.raw_bbu[i]): 
                self.x[i] = -self.x[i] 
        
        #Feasibility Check（建议一个一个查） 
        self.feas = True 
        for i in range(self.raw_Ale.shape[0]): 
            temp_feas = feasiblity_cond(self.raw_Ale[i], self.x, self.raw_ble[i], cond = "<=") 
            if temp_feas == False:
                self.feas = False 
                if self.verbose: 
                    print("infeasible condition, type '<='") 
                    print("A: {}".format(self.raw_Ale[i]))
                    print("b: {}".format(self.raw_ble[i])) 

        for i in range(self.raw_Aeq.shape[0]): 
            temp_feas = feasiblity_cond(self.raw_Aeq[i], self.x, self.raw_beq[i], cond = "==") 
            if temp_feas == False: 
                self.feas = False 
                if self.verbose: 
                    print("infeasible condition, type '=='") 
                    print("A: {}".format(self.raw_Aeq[i]))
                    print("b: {}".format(self.raw_beq[i])) 

        for i in range(self.raw_Age.shape[0]): 
            temp_feas = feasiblity_cond(self.raw_Age[i], self.x, self.raw_bge[i], cond = ">=") 
            if temp_feas == False: 
                self.feas = False 
                if self.verbose: 
                    print("infeasible condition, type '>='") 
                    print("A: {}".format(self.raw_Age[i]))
                    print("b: {}".format(self.raw_bge[i])) 

        self.z = np.dot(self.raw_c, self.x) 

if __name__ == "__main__": 
    verbose = False 
    demo = 3  
    if demo == 1: 
        #Demo 1:https://zhuanlan.zhihu.com/p/34426575
        mode = "min" 
        c = np.array([1, 1]).astype(float)

        Ale = np.array([[1, 2], 
                        [2, 1]]).astype(float) 
        ble = np.array([1, 1]).astype(float)

        Aeq = np.array([]).astype(float)
        beq = np.array([]).astype(float)

        Age = np.array([]).astype(float)
        bge = np.array([]).astype(float)

        bbl = np.array([1, 1]).astype(float) 
        bbu = 1 - bbl 

        c_std = np.array([1, 1, 0, 0]) 
        A_std = np.array([[1, 2, 1, 0], 
                    [2, 1, 0, 1]]) 

        b_std = np.array([1, 1]) 

    if demo == 2: 
        mode = "max" 
        c = np.array([2, 3]).astype(float)

        Ale = np.array([[1, 2], 
                        [4, 0], 
                        [0, 4]]).astype(float) 
        
        ble = np.array([8, 16, 12]).astype(float) 

        Aeq = np.array([]).astype(float)
        beq = np.array([]).astype(float)

        Age = np.array([]).astype(float)
        bge = np.array([]).astype(float) 

        bbl = np.array([1, 1]).astype(float) 
        bbu = 1 - bbl 

        #Demo 2:例2-1 ppdf28 
        c_std = np.array([-2, -3, 0, 0, 0]) 
        A_std = np.array([[-1, -2, -1, 0, 0], 
                          [-4, 0, 0, -1, 0],
                          [0, -4, 0, 0, -1]]) 
        
        b_std = np.array([-8, -16, -12]) 

    if demo == 3: 
        #Demo 3:例2-8 ppdf55 
        #初始化做了个微调，假设是3x1 + x2 + x3 然后x1 <= 0 
        mode = "min" 
        c = np.array([-3, 1, 1]).astype(float)

        Ale = np.array([[1, -2, 1]]).astype(float) 
        ble = np.array([11]).astype(float) 

        Aeq = np.array([[-2, 0, 1]]).astype(float)
        beq = np.array([1]).astype(float)

        Age = np.array([[-4, 1, 2]]).astype(float)
        bge = np.array([3]).astype(float) 

        bbl = np.array([1, 1, 1]).astype(float) 
        bbu = 1 - bbl 

        #标准输出 
        c_std = np.array([-3, 1, 1, 0, 0]) 
        A_std = np.array([[1, -2, 1, 1, 0],
                        [-2, 0, 1, 0, 0], 
                        [-4, 1, 2, 0, -1]]) 

        b_std = np.array([11, 1, 3]) 


    if demo == 4: 
        #Demo 4:例3-3 ppdf80 
        #问题描述 
        mode = "min" 
        c = np.array([2, 3, -5, 1]).astype(float)

        Ale = np.array([[2, 0, 2, -1]]).astype(float)
        ble = np.array([4]).astype(float)

        Aeq = np.array([[0, 1, 1, 1]]).astype(float) 
        beq = np.array([6]).astype(float)

        Age = np.array([[1, 1, -3, 1]]).astype(float) 
        bge = np.array([5]).astype(float)

        bbl = np.array([0, 1, 1, 0]).astype(float) 
        bbu = np.array([1, 0, 0, 0]).astype(float) 

        #标准输出 
        c_std = np.array([-2, 3, -5, 1, 0, 0, -1]) 

        A_std = np.array([[-2, 0, 2, -1, 1, 0, 1],
                          [0, 1, 1, 1, 0, 0, -1],
                          [-1, 1, -3, 1, 0, -1, -1]]) 

        b_std = np.array([4, 6, 5])  

    c1, A1, b1, bbu1, bbl1, cons_le, cons_eq, cons_ge, ub_index = standardize_formulation(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, mode = mode) 

    model = Linear_Programming(c, Ale, Aeq, Age, ble, beq, bge, bbl, bbu, mode, verbose) 
    model.solve() 

    model1 = LIP(c1, A1, b1, verbose = verbose) 
    model1.solve() 
    #初始化 
    
    print("solution: {}".format(model.x))  
    print("value: {:.2f}".format(model.z)) 
    print("feasibility {}".format(model.feas)) 
    



