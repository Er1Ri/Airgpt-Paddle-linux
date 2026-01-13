# -*- coding: utf-8 -*-
# @Time    : 2026/01/07
# @Describe: 自主导航版 - 持续感知与规划循环
# @Author  : Refactored by Gemini

import os
import re
import cv2
import time
import threading
from datetime import datetime

# ================= 配置区域 =================
# 强制离线模式
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

# DeepSeek API Key
DEEPSEEK_API_KEY = "sk-81d66b953f984c17a36ff91ab8c1e2a1"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MY_MODEL = "deepseek-chat"
# ===========================================

# 导入 Tello 封装类
from tello_wrapper_ob import TelloWrapper

try:
    from openai import OpenAI

    _USE_NEW_OPENAI_SDK = True
except Exception:
    import openai

    _USE_NEW_OPENAI_SDK = False


class AutonomousTelloAgent:
    def __init__(self):
        # 1. 初始化 DeepSeek
        self._init_llm()

        # 2. 初始化 Tello
        print(">>> 正在初始化 Tello 及感知模型...")
        self.tw = TelloWrapper()

        # 3. 创建日志目录
        self.log_dir = f"inference_logs_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        print(f">>> 本次飞行日志将保存至: {self.log_dir}")

        # 4. 状态变量
        self.history_actions = []  # 记录执行过的动作
        self.max_steps = 20  # 防止无限循环的安全上限

    def _init_llm(self):
        if _USE_NEW_OPENAI_SDK:
            self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        else:
            openai.api_key = DEEPSEEK_API_KEY
            openai.api_base = DEEPSEEK_BASE_URL
            self.client = openai

    def ask_deepseek(self, messages):
        """发送请求给 DeepSeek"""
        try:
            if _USE_NEW_OPENAI_SDK:
                completion = self.client.chat.completions.create(
                    model=MY_MODEL, messages=messages, temperature=0.1, stream=False
                )
                return completion.choices[0].message.content
            else:
                completion = self.client.ChatCompletion.create(
                    model=MY_MODEL, messages=messages, temperature=0.1, stream=False
                )
                return completion["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"!!! DeepSeek API 调用失败: {e}")
            return ""

    def extract_python_code(self, content):
        """提取代码块"""
        if not content: return None
        # 优先匹配 python 代码块
        m = re.search(r"```python\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
        if m: return m.group(1).strip()
        # 兜底匹配
        m = re.search(r"```(.*?)```", content, re.DOTALL)
        if m: return m.group(1).strip()
        return None

    def perceive_and_save(self, step_count):
        """
        核心功能：采集图像 -> 识别 -> 画框 -> 保存 -> 返回LLM观测数据
        """
        # 1. 采集图像
        img = self.tw.get_image()
        if img is None:
            print("Warning: 暂无图像")
            return None, "无法获取图像"

        # 2. 识别与分析
        obj_name_list = self.tw.get_objects(img)
        ob_for_llm = self.tw.ob_objects_llm(obj_name_list)

        # 3. 画框并保存 (实现"每一步box好的图像输出")
        _, _, annotated_frame = self.tw.ob_objects(obj_name_list)

        if annotated_frame is not None:
            # ================== 【新增修改】 ==================
            # 颜色修正：GroundingDINO 返回的是 RGB，OpenCV 需要 BGR
            # 如果不加这行，保存的图片颜色会反转 (如人脸发蓝)
            annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
            # =================================================

            # 加上时间戳和步数
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{self.log_dir}/step{step_count:02d}_{timestamp}.jpg"

            # 保存到硬盘 (cv2.imwrite 需要 BGR 格式)
            cv2.imwrite(filename, annotated_frame)

            # 实时弹窗展示 (cv2.imshow 需要 BGR 格式)
            cv2.imshow("Real-time Detection", annotated_frame)
            cv2.waitKey(1)
            print(f"    [图] 已保存观测结果: {filename}")

        return ob_for_llm, obj_name_list

    def build_system_prompt(self):
        return """
你是一个 Tello 无人机的自主导航大脑。你正在执行一个连续的任务。
你将进入一个"观察-思考-行动"的循环。每一次，我会给你当前的视觉观测。

【你的任务】：
根据当前的观测和最终目标，只生成**下一步**最合理的动作代码。
不要一次性生成整个任务的代码，因为环境会变。

【可用指令】：
tw.takeoff(), tw.land()
tw.forward(m), tw.back(m), tw.up(m), tw.down(m) (建议每次移动 0.2 - 0.5 米，以便持续修正)
tw.turn_left(deg), tw.turn_right(deg) (每次建议 15-30 度)
# 如果任务已完成或无法继续，请输出注释 # FINISH

【输出格式】：
必须包含 ```python ``` 代码块。不要废话。
"""

    def start_mission(self, high_level_instruction):
        """
        开始自主任务循环
        """
        print(f"\n====== 🚀 任务开始: {high_level_instruction} ======")
        print(f"====== 系统将进入自动循环模式 (上限 {self.max_steps} 步) ======")

        # 初始对话历史
        messages = [
            {"role": "system", "content": self.build_system_prompt()},
            {"role": "user", "content": f"总任务目标：{high_level_instruction}。请开始第一步。"}
        ]

        step = 1
        try:
            while step <= self.max_steps:
                print(f"\n--- [Step {step}/{self.max_steps}] 感知与规划 ---")

                # 1. 感知环节 (Perceive)
                ob_for_llm, raw_objs = self.perceive_and_save(step)
                if ob_for_llm is None:
                    print("感知失败，重试...")
                    time.sleep(1)
                    continue

                drone_state = self.tw.get_drone_state()
                print(f"    [态] 姿态: {drone_state}")
                print(f"    [观] 视野物体: {raw_objs}")

                # 2. 构建 Prompt (Plan)
                # 告诉 LLM 当前的情况，让它决定下一步
                step_prompt = f"""
当前步骤: {step}
无人机状态: {drone_state}
视觉观测 (物体, 距离m, 角度deg): {ob_for_llm}
历史动作: {self.history_actions[-3:]} (最近3步)

请根据总目标 "{high_level_instruction}" 生成下一步动作代码。
如果目标已达成，请生成 tw.land() 并在代码注释中标记 # FINISH
"""
                messages.append({"role": "user", "content": step_prompt})

                # 3. 请求 LLM
                print("    [脑] 正在思考下一步...")
                response_text = self.ask_deepseek(messages)

                # 保持对话历史不过长 (滑动窗口，保留 System + Task + 最近几轮)
                # 这里简单处理：把回答加入历史
                messages.append({"role": "assistant", "content": response_text})

                # 4. 执行代码 (Act)
                code = self.extract_python_code(response_text)
                if code:
                    print(f"    [行] 执行代码: \n{code}")
                    try:
                        # 记录动作
                        self.history_actions.append(code)

                        # 注入 tw 实例并执行
                        exec_globals = {"tw": self.tw}
                        exec(code, exec_globals, {})

                        # 检查是否包含结束标志
                        if "FINISH" in code or "# 任务完成" in code:
                            print("\n>>> ✅ 模型判定任务完成，退出循环。")
                            break

                    except Exception as e:
                        print(f"    [Err] 执行出错: {e}")
                else:
                    print("    [Err] 未生成有效代码")

                step += 1
                # 简单的频率控制，防止请求过快
                time.sleep(1)

        except KeyboardInterrupt:
            print("\n>>> 🛑 用户强制中断 (Emergency Stop)")
            self.tw.client.land()
        finally:
            print(">>> 任务结束，正在保存资源...")
            cv2.destroyAllWindows()
            try:
                self.tw.client.streamoff()
            except:
                pass


if __name__ == "__main__":
    agent = AutonomousTelloAgent()

    # 获取用户的高层指令
    instruction = input("请输入总任务指令 (例如: 起飞，找到前面的椅子并飞到它面前): ")

    if instruction:
        agent.start_mission(instruction)