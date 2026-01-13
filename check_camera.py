import cv2
import time
from djitellopy import Tello


def run_stream():
    # 1. 初始化 Tello 对象
    print("正在初始化 Tello...")
    tello = Tello()

    # 2. 连接无人机
    try:
        tello.connect()
        print(f"连接成功! 电量: {tello.get_battery()}%")
    except Exception as e:
        print(f"连接失败: {e}")
        return

    # 3. 开启视频流
    # 这会向无人机发送 'streamon' 指令，并启动本地的 UDP 监听
    print("正在开启视频流 (streamon)...")
    tello.streamon()

    # 4. 获取帧读取器 (Frame Reader)
    # djitellopy 会自动创建一个后台线程，使用 FFmpeg 解码视频流
    # 我们只需要从这个对象里不断读取 .frame 属性即可
    frame_reader = tello.get_frame_read()

    print("视频流已启动。按 'q' 键退出。")
    print("------------------------------------------------")

    # 5. 循环显示图像
    try:
        while True:
            # 直接从 frame_reader 获取当前最新的一帧
            # 原始格式通常已经是 RGB 或 BGR (取决于 djitellopy 版本，通常 OpenCV 显示需要 BGR)
            frame = frame_reader.frame

            # 刚启动时 frame 可能是 None，需要等待
            if frame is None:
                time.sleep(0.1)
                continue

            # 颜色调整：djitellopy 默认输出 RGB，OpenCV 需要 BGR
            # 如果画面颜色正常（人脸不发蓝），可以注释掉这一行
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            cv2.imshow("Tello Simple Stream", frame)

            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            # 稍微休眠，避免占用过多 CPU
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n检测到强制中断...")

    finally:
        # 6. 清理资源 (非常重要！)
        # 必须显式关闭视频流和连接，否则下次运行会报 "Address already in use"
        print("正在关闭资源...")
        cv2.destroyAllWindows()
        try:
            tello.streamoff()  # 发送 streamoff 指令
            tello.end()  # 关闭 UDP 端口和后台线程
        except:
            pass
        print("程序已结束")


if __name__ == "__main__":
    run_stream()