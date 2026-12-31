import numpy as np
import cv2
import matplotlib.pyplot as plt

class Target_Detector:
    def __init__(self,target_size = None,target_ids = None):
        self.target_size = target_size
        self.target_ids = target_ids
        self.Targets_in_IMG ={}

    def calc_disttace(center,point):
        delta = point-center
        delta2 = delta*delta
        distance = sum(delta2)**(1/2)
        return distance
    def has_hole(obj_id, hierarchy):
        for h in hierarchy:
            parent = h[3]
            if parent == obj_id:
                return True   
        return False
    def point_from_three(self,points):
        return (points[0]+points[1]+points[2])/3
    def check_values_between_three(self,points,img):
        point_btw1 = self.point_from_three(points)
        return img[int(point_btw1[1]),int(point_btw1[0])]
    def point_beetween(self,center,point):
        return (center+point)/2
    def check_values_between(self,center,point,img):
        point_btw1 = self.point_beetween(center,point)
        point_btw2 = self.point_beetween(center,point_btw1)
        return img[int(point_btw2[1]),int(point_btw2[0])]
    def check_4_values_between(self,point1,center,point2,img):
        subcenter_1c = self.point_beetween(point1,center)
        subcenter_2c = self.point_beetween(point2,center)
        value_1 = self.check_values_between(point1,subcenter_1c,img)
        value_2 = self.check_values_between(center,subcenter_1c,img)
        value_3 = self.check_values_between(center,subcenter_2c,img)
        value_4 = self.check_values_between(point2,subcenter_2c,img)
        return np.array([value_1,value_2,value_3,value_4],dtype=np.uint8)
    def check_5_values_between(self,point1,center,point2,point_d,point_f,img):
        subcenter_1c = self.point_beetween(point1,center)
        subcenter_2c = self.point_beetween(point2,center)
        value_1 = self.check_values_between(point1,subcenter_1c,img)
        value_2 = self.check_values_between(center,subcenter_1c,img)
        value_3 = self.check_values_between(center,subcenter_2c,img)
        value_4 = self.check_values_between(point2,subcenter_2c,img)
        value_5 = self.check_values_between_three([point2,point_d,point_f],img)
        return np.array([value_1,value_2,value_3,value_4,value_5],dtype=np.uint8)
    def translate_DL_TR_points(self,center,point):
        new_point = (center + point*2)/3
        return new_point
    def translate_TL_point(self,point_DR,point):
        new_point = (point_DR + point*4)/5
        return new_point
    def calculate_new_center(self,points):
        sum = np.array([0.0,0.0])
        for kay,point in points.items():
            if '_t' in kay:
                sum+=point
        return sum/4

    def translate_points(self,points):
        points['DR_t'] = points['DR']
        points['DL_t'] = self.translate_DL_TR_points(points['center'],points['DL'])
        points['TR_t'] = self.translate_DL_TR_points(points['center'],points['TR'])
        points['TL_t'] = self.translate_TL_point(points['DR'],points['TL'])
        points['center_t'] = self.calculate_new_center(points)
        return points
    
    def get_ID(self,points,H,img):
        ID_IMG = ((cv2.warpPerspective(img, H, (40, 40)))[5::10,5::10]/255).astype(np.int16)
        ID_List = ID_IMG.tolist()
        ID_LIST_TEXT = list(map(str,ID_List[0][0:4]+[ID_List[2][0]]+[ID_List[1][0]]+[ID_List[2][3]]+[ID_List[1][3]]+ID_List[3][0:3]))
        points['ID'] = int('0b'+''.join(ID_LIST_TEXT[::-1]),2)
        return points

    def get_target_transform_and_ID(self,points,img):
        Perspective = {'center': np.array([20,20], dtype=np.int16),
                    'TL': np.array([0,0], dtype=np.int16),
                    'TR': np.array([40,0], dtype=np.int16),
                    'DL': np.array([0,40], dtype=np.int16),
                    'DR':np.array([40,40], dtype=np.int16)}
        src = np.float32([points['TL_t'], points['TR_t'],
                    points['DL_t'], points['DR_t']])
        dst = np.float32([
            Perspective['TL'], Perspective['TR'],
            Perspective['DL'], Perspective['DR']
        ])
        H = cv2.getPerspectiveTransform(src, dst)
        points = self.get_ID(points,H,img)
        return points

    def get_all_vector_point(self,points,img):
        n = len(points)
        for i in range(n):
            a = points[(i-1) % n]
            b = points[i]
            c = points[(i+1) % n]
            d = points[(i+2) %n]
            e = points[(i+3) %n]
            f = points[(i+4) %n]
            center =  self.point_beetween(a,c)
            BXBWXB = np.array([0,0,255,0],dtype=np.uint8)
            BXWBXB = np.array([0,255,0,0],dtype=np.uint8)
            BXWWBW = np.array([0,255,255,0,255],dtype=np.uint8)
            # WBWWXB = np.array([255,0,255,255,0],dtype=np.uint8)
            first_diagonal = self.check_4_values_between(a,center,c,img)
            if np.array_equal(BXBWXB,first_diagonal):
                second_diagonal = self.check_5_values_between(b,center,e,d,f,img)
                if np.array_equal(BXWWBW,second_diagonal):
                    points = {'DL':a,'TL':b,'TR':c,'DR':e,'center':center}
                    new_points = self.translate_points(points)
                    new_points = self.get_target_transform_and_ID(new_points,img)
                    return new_points
            if np.array_equal(BXWBXB,first_diagonal):
                second_diagonal = self.check_5_values_between(b,center,e,d,f,img)
                if np.array_equal(BXWWBW,second_diagonal):                    
                    points = {'DL':c,'TL':b,'TR':a,'DR':e,'center':center}
                    new_points = self.translate_points(points)
                    new_points = self.get_target_transform_and_ID(new_points,img)
                    return new_points
    def visualize_targets(self,img_path):
        IMG = cv2.imread(img_path,0)
        plt.imshow(IMG, cmap="gray")
        colors = {
            'DL':'r','TL':'c','TR':'m','DR':'y','center':'lightgreen',
            'DL_t':'r','TL_t':'c','TR_t':'m','DR_t':'y','center_t':'lightgreen'
        }
        targets = self.Targets_in_IMG[img_path]
        for target_id,target in targets.items():
            for kay,point in target.items():
                if kay!='ID':
                    plt.scatter(point[0],point[1],c=colors[kay])
                    if kay=='center':
                        plt.text(point[0]+2,point[1]+2,str(target_id),
                        fontsize=12,
                        color='blue')
        plt.show()
    def visualize_targets_directly_from_IMG(self,IMG):
        plt.imshow(IMG, cmap="gray")
        colors = {
            'DL':'r','TL':'c','TR':'m','DR':'y','center':'lightgreen',
            'DL_t':'r','TL_t':'c','TR_t':'m','DR_t':'y','center_t':'lightgreen'
        }
        targets = self.Targets_in_IMG['Direct_IMG']
        for target_id,target in targets.items():
            for kay,point in target.items():
                if kay!='ID':
                    plt.scatter(point[0],point[1],c=colors[kay])
                    if kay=='center':
                        plt.text(point[0]+2,point[1]+2,str(target_id),
                        fontsize=12,
                        color='blue')
        plt.show()
    def get_fig(self,img_path):
        fig, ax = plt.subplots()
        IMG = cv2.imread(img_path,0)
        ax.imshow(IMG, cmap="gray")
        colors = {
            'DL':'r','TL':'c','TR':'m','DR':'y','center':'lightgreen',
            'DL_t':'r','TL_t':'c','TR_t':'m','DR_t':'y','center_t':'lightgreen'
        }
        targets = self.Targets_in_IMG[img_path]
        for target_id,target in targets.items():
            for kay,point in target.items():
                if kay!='ID':
                    ax.scatter(point[0],point[1],c=colors[kay])
                    if kay=='center':
                        ax.text(point[0]+2,point[1]+2,str(target_id),
                        fontsize=12,
                        color='blue')
        ax.axis("off")
        return fig, ax
    def get_fig_directly_from_IMG(self,IMG):
        fig, ax = plt.subplots()
        # IMG = cv2.imread(img_path,0)
        ax.imshow(IMG, cmap="gray")
        colors = {
            'DL':'r','TL':'c','TR':'m','DR':'y','center':'lightgreen',
            'DL_t':'r','TL_t':'c','TR_t':'m','DR_t':'y','center_t':'lightgreen'
        }
        targets = self.Targets_in_IMG['Direct_IMG']
        for target_id,target in targets.items():
            for kay,point in target.items():
                if kay!='ID':
                    ax.scatter(point[0],point[1],c=colors[kay])
                    if kay=='center':
                        ax.text(point[0]+2,point[1]+2,str(target_id),
                        fontsize=12,
                        color='blue')
        ax.axis("off")
        return fig, ax
    
    def look_4_targest_directly_from_IMG(self,img):
        _, binary = cv2.threshold(
                    img,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )
        binary = cv2.bitwise_not(binary)
        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        binary_ORG = cv2.bitwise_not(binary)
        targets = {}
        for cnt in contours:
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(
                cnt,
                epsilon,
                True
            )
            points = approx.reshape(-1,2)
            target = self.get_all_vector_point(points,binary_ORG)
            if target:
                targets[target['ID']] = target
        if targets:
            self.Targets_in_IMG['Direct_IMG'] = targets
    def any_targets(self):
        if self.Targets_in_IMG:
            return True
        return False
    def look_4_targets(self,img_path):
        Test_0 = cv2.imread(img_path,0)
        _, binary = cv2.threshold(
            Test_0,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        binary = cv2.bitwise_not(binary)
        contours, hierarchy = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        binary_ORG = cv2.bitwise_not(binary)
        targets = {}
        for cnt in contours:
            epsilon = 0.02 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(
                cnt,
                epsilon,
                True
            )
            points = approx.reshape(-1,2)
            target = self.get_all_vector_point(points,binary_ORG)
            if target:
                targets[target['ID']] = target
        if targets:
            self.Targets_in_IMG[img_path] = targets