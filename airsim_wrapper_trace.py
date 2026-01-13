import sys
import cv2
sys.path.append('./external-libraries')
import airsim
import math
import numpy as np
import yaml
import fastdeploy as fd


objects_dict = {
    "普通可乐": "airsim_coca",
    "兰花": "airsim_lanhua",
    "椰子水": "airsim_yezishui",
    "小鸭子": "airsim_duck",
    "镜子": "airsim_mirror_06",
    "方桌": "airsim_fangzhuo",
}


class AirSimWrapper:
    def __init__(self,ip=""):
        if ip == "":
            self.client = airsim.MultirotorClient()
        else:
            self.client = airsim.MultirotorClient(ip=ip)
        self.client.confirmConnection()
        self.client.enableApiControl(True)
        self.client.armDisarm(True)

        #目标检测算法
        infer_cfg = open('yolov5s_infer/infer_cfg.yml')
        data = infer_cfg.read()
        yaml_reader = yaml.load(data, Loader=yaml.FullLoader)
        label_list = yaml_reader['label_list']
        self.label_list = label_list #类别列表

        #初始化目标检测模型
        runtime_option = fd.RuntimeOption()
        self.model = fd.vision.detection.YOLOv5(
            "yolov5s_infer/model.pdmodel",
            "yolov5s_infer/model.pdiparams",
            runtime_option=runtime_option,
            model_format=fd.ModelFormat.PADDLE)


    def takeoff(self):
        self.client.takeoffAsync().join()

    def land(self):
        self.client.landAsync().join()

    def get_drone_position(self):
        pose = self.client.simGetVehiclePose()
        yaw_degree = math.degrees(pose.orientation.z_val)  # angle in degree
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
        orientation_quat = self.client.simGetVehiclePose().orientation
        yaw = airsim.to_eularian_angles(orientation_quat)[2] # get the yaw angle
        yaw_degree = math.degrees(yaw)
        return yaw_degree # return the yaw angle in degree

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

    def get_image(self):
        """
        获得前置摄像头渲染图像
        :return:
        """
        camera_name = '0'  # 前向中间	0,底部中间 3
        image_type = airsim.ImageType.Scene  # 彩色图airsim.ImageType.Scene, Infrared
        response = self.client.simGetImage(camera_name, image_type, vehicle_name='')  # simGetImage接口的调用方式如下
        img_bgr = cv2.imdecode(np.array(bytearray(response), dtype='uint8'), cv2.IMREAD_UNCHANGED)  # 从二进制图片数据中读
        img = cv2.cvtColor(img_bgr, cv2.COLOR_RGBA2RGB)  # 4通道转3
        return img

    def detector_objects(self, img):
        """
        在图像 img 上运行对象检测模型，并返回两个变量 - obj_list，它是场景中检测到的对象名称的列表。obj_locs，每个对象在图像中的边界框坐标列表。
        :param img:
        :return:obj_id_list,obj_locs,img_with_box #带box的图片
        """
        #目标检测
        result = self.model.predict(img)
        obj_id_list = result.label_ids
        #[xmin, ymin, xmax, ymax]
        obj_locs = result.boxes
        #画框
        img_with_box = fd.vision.vis_detection(img, result)
        return obj_id_list, obj_locs,img_with_box








