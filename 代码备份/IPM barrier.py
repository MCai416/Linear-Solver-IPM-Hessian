import numpy as np 
from copy import deepcopy 

#Log Barrier Interior Point Method 

def barrier(c, A, b, x, t, a0 = 0.99999): 
    denom = np.matmul(A, x) - b 
    n_x = x.shape[0] 
    J = t*c - np.matmul(A.transpose(), 1/denom) 
    
    H = np.matmul(A.transpose(), np.matmul(np.diag(1/np.power(denom, 2)), A))
    D = np.matmul(np.linalg.inv(H), J) 

    r_x = x/D[:n_x]
    a_x = np.max([0, np.min([1, np.min([r_x[r_x > 0]])])])
    x1 = x - a0*a_x*D  
    return x1 

if __name__ == "__main__": 
    #"""
    #Demo 1:https://zhuanlan.zhihu.com/p/34426575 
    c = np.array([1, 1]) 
    A = np.array([[1, 2], 
                  [2, 1],
                  [-1, 0], 
                  [0, -1]]) 

    b = np.array([1, 1, 0, 0]) 
    #""" 
    """
    #Demo 2:例2-1 ppdf28 
    c = np.array([-2, -3, 0, 0, 0]) 
    A = np.array([[-1, -2, -1, 0, 0], 
                  [-4, 0, 0, -1, 0],
                  [0, -4, 0, 0, -1]]) 

    b = np.array([-8, -16, -12]) 
    #""" 
    """
    #Demo 3:例2-8 ppdf42 
    c = np.array([-3, 1, 1, 0, 0]) 
    A = np.array([[1, -2, 1, 1, 0], 
                  [-4, 1, 2, 0, -1],
                  [-2, 0, 1, 0, 0]]) 

    b = np.array([11, 3, 1])  
    #""" 
    """
    #Demo 4:例3-3 ppdf42 

    c = np.array([-2, 3, -5, 1, -1, 0, 0]) 
    A = np.array([[-1, 1, -3, 1, -1, -1, 0], 
                  [-2, 0, 2, -1, 1, 0, 1],
                  [0, 1, 1, 1, -1, 0, 0]]) 

    b = np.array([5, 4, 6]) 
    """

    x = np.ones(c.shape[0])*0.3 

    t = 1 #这里是采用Barrier method的计数方法，t->inf，对应μ->0 
    sigma_ = 2  
    prec = 1E-6 
    
    for _ in range(100): 
        prev_x = deepcopy(x) 

        print(_, x, t) 
        x = barrier(c, A, b, x, t) 
        t = t*sigma_ 
        if np.max(np.abs(x-prev_x)) < prec: 
            break 

    print(_+1, x, t) 

    
