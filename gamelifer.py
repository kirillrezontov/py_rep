import numpy as np
import matplotlib.pyplot as plt

def cadr(a):
    b=np.zeros((a.shape[0]+2,a.shape[0]+2))
    b[1:-1,1:-1]=a
    c=(b[0:-2, 0:-2]+b[0:-2, 1:-1]+b[0:-2,2:]+
       b[1:-1, 0:-2]+b[1:-1, 2:]+
       b[2:,0:-2]+b[2:, 1:-1]+b[2:,2:])
    return (c==3)|((c==2)&(a==1))
matrix=(np.random.randint(0, 4, (64,64))==1)
while True:
    plt.imshow(matrix==0, cmap="gray")
    plt.draw()
    plt.pause(0.2)
    new_matrix=cadr(matrix)
    if np.array_equal(new_matrix, matrix) or np.array_equal(new_matrix, np.zeros_like(new_matrix)):
        break
    else:
        matrix=new_matrix