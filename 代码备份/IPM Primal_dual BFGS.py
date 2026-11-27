import numpy as np 
from copy import deepcopy 

#Primal-Dual Interior Point Method 
#我们先把不等式变为等式，完了之后再测 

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

def IP_armijo(c, A, b, x, y, s, t, dx, dy, ds, a0 = 1, beta = 0.9, gamma = 1E-4): 
    fx = IP_lagrangian(c, A, b, x, y, t) 
    Jx = IP_jacobian(c, A, b, x, y, s, t) 

    fa0 = IP_lagrangian(c, A, b, x+a0*dx, y+a0*dy, t) 
    armijo_cond = (fa0 <= fx + gamma*a0*np.dot(Jx[:dy.shape[0]+dx.shape[0]].transpose(), np.concatenate((dx, dy))))
    while armijo_cond == False: 
        a0 = a0*beta 
        fa0 = IP_lagrangian(c, A, b, x+a0*dx, y+a0*dy, t) 
        armijo_cond = (fa0 <= fx + gamma*a0*np.dot(Jx[:dy.shape[0]+dx.shape[0]].transpose(), np.concatenate((dx, dy))))
        #print(False) 
        if a0 < 1E-4:
            break 


    #print(True) 
    return a0 

def line_search(x, D_x, beta=0.8):
    """
    Perform line search to find a feasible step size.
    """
    alpha = 1.0  # Initial step size
    for _ in range(100): 
        x_new = x + alpha * D_x
        if np.all(x_new > 0):  # Feasibility check
            break
        alpha *= beta  # Reduce step size
        if _ == 99: 
            alpha = 0 
    return alpha 

def primal_dual_BFGS(c, A, b, x, y, s, t, Binv, a0 = 1):

    #如果是BFGS建议使用双循环，因为BFGS的更新速度跟不上central path的收敛速度 
    n_x = c.shape[0]
    n_y = b.shape[0]
    rank = n_y + 2 * n_x 

    J = IP_jacobian(c, A, b, x, y, s, t)

    D = np.matmul(Binv, J)

    #r_x = x/D[:n_x] 
    #r_l = np.append(y, s)/D[n_x:] 
    #a_x = np.max([0, np.min([1, np.min([r_x[r_x > 0]])])])
    #a_l = np.max([0, np.min([1, np.min([r_l[r_l > 0]])])]) 
    

    #D1 = np.zeros_like(D) 
    #D1[:n_x] = -a_x*D[:n_x]
    #D1[n_x:n_x+n_y] = -a_l*D[n_x:n_x+n_y] 
    #D1[n_x+n_y:] = - a_l*D[n_x+n_y:] 

    a_x = line_search(x, -D[:n_x])
    a_l = line_search(np.append(y, s), -D[n_x:]) 
    
    #print(a_x, a_l) 
    #a1 = IP_armijo(c, A, b, x, y, s, t, D1[:n_x], D1[n_x:n_x+n_y], D1[n_x+n_y:], a0 = a0, beta = 0.9, gamma = 0.1)

    x1 = x - a0*a_x*D[:n_x]
    y1 = y - a0*a_l*D[n_x:n_x+n_y] 
    s1 = s - a0*a_l*D[n_x+n_y:] 

    dx = np.concatenate(((x1-x), (y1-y), (s1-s))).reshape(-1, 1)
    dJ = (IP_jacobian(c, A, b, x1, y1, s1, t) - J).reshape(-1, 1) 

    I = np.identity(Binv.shape[0]) 
    rho = np.matmul(dx.transpose(), dJ)[0, 0] 
    R1 = I - np.matmul(dx, dJ.transpose())/rho 
    R2 = I - np.matmul(dJ, dx.transpose())/rho 
    R3 = np.matmul(dx, dx.transpose())/rho 

    Binv1 = np.matmul(R1, np.matmul(Binv, R2)) + R3 

    return x1, y1, s1, Binv1 


if __name__ == "__main__": 
    """
    #Demo 1:https://zhuanlan.zhihu.com/p/34426575
    c = np.array([1, 1, 0, 0]) 
    A = np.array([[1, 2, 1, 0], 
                [2, 1, 0, 1]]) 

    b = np.array([1, 1]) 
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
    
    #Demo 4:例3-3 ppdf42 
    #问题描述
    c = np.array([-2, 3, -5, 1, -1, 0, 0]) 
    A = np.array([[-1, 1, -3, 1, -1, -1, 0], 
                  [-2, 0, 2, -1, 1, 0, 1],
                  [0, 1, 1, 1, -1, 0, 0]]) 

    b = np.array([5, 4, 6]) 


    #初始化 
    x = np.ones(c.shape[0]) 
    s = np.ones(x.shape[0]) 
    y = np.ones(b.shape[0])  
    B = np.identity(x.shape[0]+y.shape[0]+s.shape[0]) 
    t = 1 
    sigma_ = 10
    prec = 1E-6 

    for t_ in range(1): 
        B = np.identity(x.shape[0]+y.shape[0]+s.shape[0]) 

        for _ in range(100): 
            #print(_) 
            prev_x = deepcopy(x) 
            prev_y = deepcopy(y) 
            prev_s = deepcopy(s) 
            prev_B = deepcopy(B) 
            x, y, s, B = primal_dual_BFGS(c, A, b, x, y, s, t, prev_B) 

            #收敛条件 
            #if np.max(np.abs(np.concatenate((x, y, s)) - np.concatenate((prev_x, prev_y, prev_s)))) < prec: 
            #    break 

        t = t*sigma_ 

    print(t_+1) 
    print("x :", x.round(4)) 
    print("l: ", y.round(4)) 
    print("l slack: ", s.round(4)) 

