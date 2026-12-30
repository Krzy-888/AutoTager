import numpy as np
import cv2
import matplotlib.pyplot as plt

class Target_Generator:
    def __init__(self):
        self.ZeroTarget = [
            [0,0,0,0,0,0],
            [0,0,0,0,0,0],
            [0,0,1,1,0,0],
            [0,0,0,1,0,0],
            [0,0,0,0,0,0],
            [0,0,0,0,0,1]
        ]
        self.canvas =  np.zeros((900,900),dtype=np.uint8)
        self.value = np.ones((150,150),dtype=np.uint8)* 255

    def gen_targets(self,number):
        TargetID = list(bin(number))[2:]
        NewTargetCanvas = self.canvas.copy()
        for i,val in enumerate(TargetID[::-1]):
            if i in (0,1,2,3):
                self.ZeroTarget[1][i+1] = int(val)
            if i in (4,5):
                self.ZeroTarget[2+i%2][1] = int(val)
            if i in (6,7):
                self.ZeroTarget[2+i%2][4] = int(val)
            if i in (8,9,10):
                self.ZeroTarget[4][i-7] = int(val)
        for i,row in enumerate(self.ZeroTarget):
            for j,cell in enumerate(row):
                if cell:
                    NewTargetCanvas[0+150*i:150+150*i,0+150*j:150+150*j] = self.value
        return NewTargetCanvas
    def save_n_targets(self,n):
        for i in range(n):
            NewTarget = self.gen_targets(i)
            cv2.imwrite(f"NewTarget_{i}.png", NewTarget)
    def save_target(self,n):
        NewTarget = self.gen_targets(n)
        cv2.imwrite(f"NewTarget_{n}.png", NewTarget)


