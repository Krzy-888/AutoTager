from AutoTag import *
import numpy as np
import cv2
import matplotlib.pyplot as plt

Generator_test = Target_Generator.Target_Generator()
Generator_test.save_target(12)
detector = Target_Detector.Target_Detector()
detector.look_4_targets('NewTarget_12.png')
detector.visualize_targets('NewTarget_12.png')