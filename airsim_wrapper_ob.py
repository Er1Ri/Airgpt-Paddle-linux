import sys
import io
import os
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import cv2
sys.path.append('./external-libraries')
import cosysairsim as airsim
import math
import numpy as np
import random
import torch
from torchvision.ops import box_convert
from PIL import Image

from ram.models import ram
from ram import inference_ram as inference
from ram import get_transform
from groundingdino.util.inference import load_model, load_image, predict, annotate

BOX_TRESHOLD = 0.25
TEXT_TRESHOLD = 0.25


objects_dict = {}

class AirSimWrapper:
    def __init__(self,ip=""):
        if ip == "":
            self.client = airsim.MultirotorClient()
        else:
            self.client = airsim.MultirotorClient(ip=ip)
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)


        #图像信息
        self.image_data = "" #一般图像数据
        self.img_depth_planar = "" #深度图像，到相平面
        self.img_depth_perspective = "" #到相机

        self.img = "" #open cv图像

        #目标识别
        ram_model = ram(pretrained='pretrained/ram_swin_large_14m.pth',
                         image_size=384,
                         vit='swin_l')
        '''
        ram_model.eval()
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


        self.device = device
        self.ram_model = ram_model.to(device)
'''
        #目标检测

        ram_model.eval()
        # 设备策略：RAM 放 CPU，DINO 放 GPU（如果有）
        self.ram_device = torch.device("cpu")
        self.dino_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = self.ram_device  # 保持你原先 get_objects 用 self.device 的写法不崩
        self.ram_model = ram_model.to(self.ram_device)
        self.dino_model = load_model("GroundingDINO-34ef00dcdf5cadb84c21b59db4fc42a4d4c75047/groundingdino/config/GroundingDINO_SwinT_OGC.py", "pretrained/groundingdino_swint_ogc.pth")



    def takeoff(self):
        self.client.takeoffAsync().join()

    def land(self):
        self.client.landAsync().join()

    def get_drone_position(self):
        pose = self.client.simGetVehiclePose()
        yaw_degree = self.get_yaw()  # angle in degree
        return [pose.position.x_val, pose.position.y_val, pose.position.z_val,yaw_degree]

    def fly_to(self, point):
        if point[2] > 0:
            self.client.moveToPositionAsync(point[0], point[1], -point[2], 1).join()
        else:
            self.client.moveToPositionAsync(point[0], point[1], point[2], 1).join()


    def fly_path(self, points):
        airsim_points = []
        for point in points:
            if point[2] > 0:
                airsim_points.append(airsim.Vector3r(point[0], point[1], -point[2]))
            else:
                airsim_points.append(airsim.Vector3r(point[0], point[1], point[2]))
        self.client.moveOnPathAsync(airsim_points, 5, 120, airsim.DrivetrainType.ForwardOnly, airsim.YawMode(False, 0), 20, 1).join()

    def set_yaw(self, yaw):
        self.client.rotateToYawAsync(yaw, 5).join()

    def get_yaw(self):
        '''orientation_quat = self.client.simGetVehiclePose().orientation
        yaw = airsim.to_eularian_angles(orientation_quat)[2] # get the yaw angle
        yaw_degree = math.degrees(yaw)
        return yaw_degree # return the yaw angle in degree'''
        # 获取四元数
        orientation_quat = self.client.simGetVehiclePose().orientation

        # 提取分量
        w = orientation_quat.w_val
        x = orientation_quat.x_val
        y = orientation_quat.y_val
        z = orientation_quat.z_val

        # 手动计算 Yaw (Z轴旋转)
        t3 = +2.0 * (w * z + x * y)
        t4 = +1.0 - 2.0 * (y * y + z * z)
        yaw = math.atan2(t3, t4)

        yaw_degree = math.degrees(yaw)

        # 【关键】确保这里有 return，且缩进正确！
        return float(yaw_degree)

    def get_position(self, object_name):
        query_string = objects_dict[object_name] + ".*"
        object_names_ue = []
        while len(object_names_ue) == 0:
            object_names_ue = self.client.simListSceneObjects(query_string)
        pose = self.client.simGetObjectPose(object_names_ue[0])
        yaw_degree = math.degrees(pose.orientation.z_val) #angle in degree
        
        return [pose.position.x_val, pose.position.y_val, pose.position.z_val, yaw_degree]

    def reset(self):
        self.client.reset()

    def get_distance(self):
        """
        get the distance between the quadcopter and the nearest obstacle
        :return: distance, the distance between the quadcopter and the nearest obstacle
        """
        distance = 100000000

        pose = self.client.simGetVehiclePose()  # get the current pose of the quadcopter
        v_p = [pose.position.x_val, pose.position.y_val, pose.position.z_val]

        # get lidar data
        lidarData = self.client.getLidarData()
        if len(lidarData.point_cloud) < 3:
            return distance # if no points are received from the lidar, return a big distance as 100000000

        points = np.array(lidarData.point_cloud, dtype=np.dtype('f4'))
        points = np.reshape(points, (int(points.shape[0] / 3), 3))
        distance_list = []
        for p in points:
            distance = np.linalg.norm(np.array(v_p) - p)
            distance_list.append(distance)

        distance = min(distance_list)
        return distance

    def look_at(self, yaw_degree):
        self.set_yaw(yaw_degree)


    def turn(self, angle):
        """
        旋转angle
        :return:
        """
        yaw_degree = self.get_yaw()
        yaw_degree = yaw_degree + angle
        self.set_yaw(yaw_degree)

    def move(self, distance):
        """
        向前移动distance距离
        :return:
        """
        step_length = distance
        cur_position = self.get_drone_position()
        yaw_degree = cur_position[3]
        #将角度转换为弧度
        yaw = math.radians(yaw_degree)
        #向前移动0.1米
        x = cur_position[0] + step_length*math.cos(yaw)
        y = cur_position[1] + step_length*math.sin(yaw)
        z = cur_position[2]
        self.fly_to([x, y, z])

        

    def turn_left(self):
        """
        左转10度
        :return:
        """
        yaw_degree = self.get_yaw()
        yaw_degree = yaw_degree - 10
        self.set_yaw(yaw_degree)


    def turn_right(self):
        """
        右转10度
        :return:
        """
        yaw_degree = self.get_yaw()
        yaw_degree = yaw_degree + 10
        self.set_yaw(yaw_degree)

    def forward(self):
        """
        向前移动1米, 太少了不动
        :return:
        """
        step_length = 1
        cur_position = self.get_drone_position()
        yaw_degree = cur_position[3]
        #将角度转换为弧度
        yaw = math.radians(yaw_degree)
        #向前移动0.1米
        x = cur_position[0] + step_length*math.cos(yaw)
        y = cur_position[1] + step_length*math.sin(yaw)
        z = cur_position[2]
        self.fly_to([x, y, z])

    def fly_by_angle_distance(self, angle_offset, distance):
        """
        根据相对角度和距离飞行（辅助函数，方便LLM调用）
        angle_offset: 相对当前的偏航角偏移（度），例如 0 是正前，90 是向右
        distance: 飞行距离（米）
        """
        # 1. 获取当前信息
        cur_pos = self.get_drone_position()  # [x, y, z, yaw]
        cur_yaw = cur_pos[3]
        z = cur_pos[2]  # 保持高度

        # 2. 计算目标绝对角度 (弧度)
        target_yaw_rad = math.radians(cur_yaw + angle_offset)

        # 3. 计算目标坐标
        target_x = cur_pos[0] + distance * math.cos(target_yaw_rad)
        target_y = cur_pos[1] + distance * math.sin(target_yaw_rad)

        # 4. 执行飞行
        self.fly_to([target_x, target_y, z])

    def get_image(self):
        """
        获得前置摄像头渲染图像
        :return:
        """
        responses = self.client.simGetImages([
            # png format
            airsim.ImageRequest(0, airsim.ImageType.Scene, pixels_as_float=False, compress=True),

            # floating point uncompressed image，深度图, 像素点代表到相平面距离
            airsim.ImageRequest(0, airsim.ImageType.DepthPlanar, pixels_as_float=True),

            # 像素点代表的到相机的距离
            airsim.ImageRequest(0, airsim.ImageType.DepthPerspective, pixels_as_float=True)
          ]
        )

        self.image_data = responses[0].image_data_uint8
        #self.img_depth_planar = np.array(responses[1].image_data_float).reshape(responses[1].height, responses[0].width)
        #self.img_depth_perspective = np.array(responses[2].image_data_float).reshape(responses[2].height, responses[1].width)
        # 1. 使用各自正确的宽和高进行 reshape
        self.img_depth_planar = np.array(responses[1].image_data_float).reshape(responses[1].height, responses[1].width)
        self.img_depth_perspective = np.array(responses[2].image_data_float).reshape(responses[2].height,
                                                                                     responses[2].width)

        # 2. 必须将深度图 Resize 到与 RGB 图一致 (640x480)，否则后续坐标对不上
        target_h, target_w = responses[0].height, responses[0].width
        self.img_depth_planar = cv2.resize(self.img_depth_planar, (target_w, target_h))
        self.img_depth_perspective = cv2.resize(self.img_depth_perspective, (target_w, target_h))

        img = cv2.imdecode(np.array(bytearray(self.image_data), dtype='uint8'), cv2.IMREAD_UNCHANGED)  # 从二进制图片数据中读
        self.img = cv2.cvtColor(img, cv2.COLOR_RGBA2RGB)  # 4通道转3

        return self.img

    def get_objects(self, img):
        """
        在图像 img 上运行对象检测模型
        :param img:
        :return:obj_list # 图片上的目标名称列表
        """
        #目标检测
        #opencv图片转bytes,pil可直接读取
        imgbytes = cv2.imencode(".jpg", img)[1].tobytes()
        byte_stream = io.BytesIO(imgbytes)
        
        transform = get_transform(image_size=384)
        image = transform(Image.open(byte_stream)).unsqueeze(0).to(self.device)
        res = inference(image, self.ram_model)
        obj_name_list = res[0].split(" | ") #res[0] 英文，res[1]中文
        return obj_name_list

    def ob_objects(self,obj_name_list):
        """
        注意需要先执行get_image，
        在图像 img 上运行对象检测模型，获得目标列表 [ <对象名称、距离、角度（以度为单位）>,...]
        :return:对象名称列表、对象信息列表、bbox图
        """

        TEXT_PROMPT = " | ".join(obj_name_list)
        #目标检测
        imgbytes = cv2.imencode(".jpg", self.img)[1].tobytes()
        byte_stream = io.BytesIO(imgbytes)
        
    
        image_source, image = load_image(byte_stream)
        
        boxes, logits, phrases = predict(
            model=self.dino_model,
            image=image, 
            caption=TEXT_PROMPT,
            box_threshold=BOX_TRESHOLD,
            text_threshold=TEXT_TRESHOLD
        )

        h, w, _ = image_source.shape
        boxes_unnorm = boxes * torch.Tensor([w, h, w, h])
        boxes_xyxy = box_convert(boxes=boxes_unnorm, in_fmt="cxcywh", out_fmt="xyxy").numpy()

        
        #[xmin, ymin, xmax, ymax]
        obj_locs = boxes_xyxy


        final_obj_list = [] #最终结果列表
        #构建目标结果
        index = 0
        for bbox in obj_locs:
            center_x = int((bbox[0] + bbox[2]) / 2)
            center_y = int((bbox[1] + bbox[3]) / 2)

            depth_distance = self.img_depth_planar[center_y, center_x, ] #相平面距离
            camera_distance = self.img_depth_perspective[center_y, center_x] #相机距离

            #求角度
            #angel = math.acos(depth_distance / camera_distance)
            # 安全计算角度
            ratio = depth_distance / (camera_distance + 1e-6)  # 加微小值防除零
            ratio = max(min(ratio, 1.0), -1.0)  # 强制限制在 [-1, 1] 之间
            angel = math.acos(ratio)
            angel_degree = math.degrees(angel)

            # 判断正负，左边为正，右边为负，只看偏航角
            if center_x < self.img.shape[1] / 2:
                # 如果目标在图像的左侧，向左转，degree 为负数
                angel_degree = -1 * angel_degree

            obj_name =  phrases[index]#获得目标名称，可能有多个

            obj_info = (obj_name, camera_distance, depth_distance, angel_degree, center_x, center_y)
            final_obj_list.append(obj_info)
            index = index + 1

        #画框
        #annotated_frame：cv2的图片，image_source：pil图片
        annotated_frame = annotate(image_source=image_source, boxes=boxes, logits=logits, phrases=phrases)
        return phrases, final_obj_list, annotated_frame


    '''def ob_objects_llm(self,obj_name_list):
        """
        注意需要先执行get_image，为llm提供观测结果
        在图像 img 上运行对象检测模型，获得目标列表 [ <对象名称、距离、角度（以度为单位）>,...] , 给到llm用于推理
        :return:[ <对象名称、距离、角度（以度为单位）>,...] 如[(门，0.53，22)，(椅子，4.84，-21)]
        """
        #获得识别结果
        ob_list, final_obj_list, annotated_frame = self.ob_objects(obj_name_list)

        final_result = []

        for obj_info in final_obj_list:
            item = (obj_info[0], obj_info[1], obj_info[3]) #obj_name, camera_distance, angel_degree
            final_result.append(item)

        return final_result'''

    def ob_objects_llm(self, obj_name_list=None):  # 1. 改为可选参数
        """
        注意需要先执行get_image，为llm提供观测结果
        如果 obj_name_list 为 None，则自动获取当前视图中的目标。
        """

        # 2. 增加自动补全逻辑
        if obj_name_list is None:
            # 如果模型没传参，我们手动刷新图像并识别物体
            img = self.get_image()
            obj_name_list = self.get_objects(img)
            # 如果什么都没识别到，给一个空列表防止报错，或者给一个通用标签
            if not obj_name_list:
                obj_name_list = ["object"]

                # 获得识别结果
        ob_list, final_obj_list, annotated_frame = self.ob_objects(obj_name_list)

        final_result = []

        for obj_info in final_obj_list:
            item = (obj_info[0], obj_info[1], obj_info[3])  # obj_name, camera_distance, angel_degree
            final_result.append(item)

        return final_result

        
        






