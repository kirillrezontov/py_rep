import matplotlib.pyplot as plt
import numpy as np

def solve(source):
    mat=np.zeros((source.shape[0]+2,source.shape[0]+2))
    mat[1:-1,1:-1]=source
    new_mat=(mat[0:-2,1:-1]+mat[0:-2,0:-2]+mat[0:-2,2:]
                      +mat[2:,1:-1]+mat[2:,0:-2]+mat[2:,2:]+
                      mat[1:-1,0:-2]+mat[1:-1,2:])

    return (new_mat==3)|((source==1)&(new_mat==2))

mat=np.zeros((64,64))
mat[30:33,30:33]=[[0,1,0],[0,0,1],[1,1,1]]
for i in range(1000):
    plt.imshow(mat==0, cmap=plt.cm.gray)
    plt.show()
    new_mat=solve(mat)
    if np.array_equal(mat,new_mat) or np.array_equal(new_mat,np.zeros(new_mat.shape)):
        break
    else:
        mat=new_mat