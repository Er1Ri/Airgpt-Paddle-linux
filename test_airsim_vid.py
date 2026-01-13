import cosysairsim as airsim
import cv2
import numpy as np
import time

# 速度设置
SPEED = 3.0  # 移动速度 (m/s)
YAW_RATE = 40  # 旋转速度 (deg/s)
Z_SPEED = 2.0  # 上升下降速度 (m/s)


def print_controls():
    print("\n=== 键盘控制指南 ===")
    print(" [w] 前进   [s] 后退")
    print(" [a] 左移   [d] 右移")
    print(" [i] 上升   [k] 下降")
    print(" [j] 左转   [l] 右转")
    print(" [t] 起飞   [x] 降落")
    print(" [q] 退出程序")
    print("====================")
    print("注意：请点击弹出的视频窗口以捕获键盘输入")


def main():
    # 1. 连接 AirSim
    client = airsim.MultirotorClient()
    try:
        client.confirmConnection()
        client.enableApiControl(True)
    except Exception as e:
        print(f"连接失败: {e}")
        return

    print_controls()

    # 初始化速度变量
    vx = 0
    vy = 0
    vz = 0
    yaw = 0

    while True:
        # 2. 获取图像 (用于显示和作为键盘事件的载体)
        responses = client.simGetImages([
            airsim.ImageRequest("0", airsim.ImageType.Scene, False, False)
        ])

        if responses:
            response = responses[0]
            img1d = np.frombuffer(response.image_data_uint8, dtype=np.uint8)
            # 简单的异常处理，防止图像数据未准备好
            if img1d.size == response.width * response.height * 3:
                img_rgb = img1d.reshape(response.height, response.width, 3)
                img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

                # 在画面上打印当前指令
                status_text = f"Vel: ({vx:.1f}, {vy:.1f}, {vz:.1f}) Yaw: {yaw}"
                cv2.putText(img_bgr, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                cv2.imshow("Keyboard Control (Click here)", img_bgr)

        # 3. 监听键盘 (等待 50ms)
        key = cv2.waitKey(50) & 0xFF

        # 重置速度 (松开按键即停止，实现类似点动的效果)
        # 如果需要持续移动，可以去掉这几行，改为按键切换状态
        vx = 0
        vy = 0
        vz = 0
        yaw = 0

        # 4. 按键映射
        if key == ord('q'):  # 退出
            break
        elif key == ord('t'):  # 起飞
            print("正在起飞...")
            client.takeoffAsync().join()
        elif key == ord('x'):  # 降落
            print("正在降落...")
            client.landAsync().join()

        # 移动控制
        elif key == ord('w'):
            vx = SPEED  # 前
        elif key == ord('s'):
            vx = -SPEED  # 后
        elif key == ord('a'):
            vy = -SPEED  # 左
        elif key == ord('d'):
            vy = SPEED  # 右

        # 高度控制
        elif key == ord('i'):
            vz = -Z_SPEED  # 上 (AirSim中 Z轴向下为正，所以负数是向上)
        elif key == ord('k'):
            vz = Z_SPEED  # 下

        # 旋转控制
        elif key == ord('j'):
            yaw = -YAW_RATE  # 左转
        elif key == ord('l'):
            yaw = YAW_RATE  # 右转

        # 5. 发送控制指令
        # 只有在有按键按下（速度不全为0）或者处于悬停状态时发送
        # moveByVelocityBodyFrameAsync: 相对于机身坐标系移动
        # 参数: vx, vy, vz, yaw_rate, duration
        # duration 设置稍大于 waitKey 的时间，保证连续按键时的平滑性
        if not (key == 255):  # 255 表示没有按键
            client.moveByVelocityBodyFrameAsync(vx, vy, vz, yaw, 0.1)
        else:
            # 无按键时悬停
            client.moveByVelocityBodyFrameAsync(0, 0, 0, 0, 0.1)

    # 清理
    client.moveByVelocityAsync(0, 0, 0, 5).join()  # 停止移动
    client.armDisarm(False)
    client.enableApiControl(False)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()