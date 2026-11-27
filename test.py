
#*args和**kwargs的一些测试 
def f1(a, *args): 
    return a, args 

a, (r1, r2, r3, r4, r5) = f1(0, 1, 2, 3, 4, 5) 
print(a, r1, r2, r3, r4, r5)