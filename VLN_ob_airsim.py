# -*- coding: utf-8 -*-
import os
import re
import cv2
import time
import sys
import logging
import datetime
import ast
from airsim_wrapper_ob import AirSimWrapper

# --- 配置部分 ---
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
DEEPSEEK_API_KEY = "sk-81d66b953f984c17a36ff91ab8c1e2a1"  # 请替换你的 Key
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
MY_MODEL = "deepseek-chat"   #deepseek-reasoner
LOOP_INTERVAL = 5.0

try:
    from openai import OpenAI

    _USE_NEW_OPENAI_SDK = True
except Exception:
    import openai

    _USE_NEW_OPENAI_SDK = False


class ErnieAirSim:
    def __init__(self,
                 system_prompt_path="system_prompts/airsim_basic_cn.txt",
                 knowledge_prompt_path="prompts/airsim_basic_cn.txt"):

        # 1. --- 初始化任务专属目录 ---
        self.base_root = "VLN_airsim"

        # 生成唯一的任务ID (如: mission_20260113_153022)
        mission_id = datetime.datetime.now().strftime("mission_%Y%m%d_%H%M%S")

        # 创建本次任务的主文件夹
        self.mission_dir = os.path.join(self.base_root, mission_id)

        # 创建图片子文件夹
        self.img_dir = os.path.join(self.mission_dir, "images")
        os.makedirs(self.img_dir, exist_ok=True)

        # 2. --- 初始化日志系统 ---
        # 日志文件直接放在任务文件夹根目录下
        log_file = os.path.join(self.mission_dir, "mission.log")

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"=== 任务初始化: {mission_id} ===")
        self.logger.info(f"数据存储路径: {self.mission_dir}")

        # 3. 初始化连接
        self.aw = AirSimWrapper(ip="172.20.10.12")

        # 4. 状态记忆
        self.last_target_distance = 999.0
        self.target_lost_counter = 0

        # 5. Prompt 设置
        default_sys_prompt = "你是一个无人机自主导航控制助手。"
        try:
            with open(system_prompt_path, "r", encoding='utf-8') as f:
                self.sysprompt = f.read()
        except Exception:
            self.sysprompt = default_sys_prompt

        self.chat_history = []
        self.window_name = "AirSim Autonomous View"

        if _USE_NEW_OPENAI_SDK:
            self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        else:
            openai.api_key = DEEPSEEK_API_KEY
            openai.api_base = DEEPSEEK_BASE_URL
            self.client = openai

        if knowledge_prompt_path and os.path.exists(knowledge_prompt_path):
            try:
                with open(knowledge_prompt_path, "r", encoding='utf-8') as f:
                    self.chat_history.append({"role": "user", "content": f.read()})
            except Exception:
                pass

    def ask(self, user_prompt: str, sys_prompt_override=None) -> str:
        sys_p = sys_prompt_override if sys_prompt_override else self.sysprompt
        messages = [{"role": "system", "content": sys_p}] + self.chat_history + \
                   [{"role": "user", "content": user_prompt}]
        try:
            if _USE_NEW_OPENAI_SDK:
                completion = self.client.chat.completions.create(
                    model=MY_MODEL, messages=messages, temperature=0.1, stream=False
                )
                text = completion.choices[0].message.content
            else:
                completion = self.client.ChatCompletion.create(
                    model=MY_MODEL, messages=messages, temperature=0.1, stream=False
                )
                text = completion["choices"][0]["message"]["content"]
            return text
        except Exception as e:
            self.logger.error(f"LLM 请求失败: {e}")
            return ""

    def extract_python_code(self, content: str):
        if not content: return None
        m = re.search(r"```python\s*(.*?)```", content, re.DOTALL | re.IGNORECASE)
        if m: return m.group(1).strip()
        m = re.search(r"```(.*?)```", content, re.DOTALL)
        if m:
            code = m.group(1)
            if code.lstrip().startswith("python"): code = code.lstrip()[6:]
            return code.strip()
        return None

    def analyze_instruction(self, instruction):
        """分析指令提取关键词"""
        self.logger.info("正在分析任务指令，提取目标关键词...")
        prompt = f"""
你的任务是从用户的自然语言指令中提取出“目标物体”的英文关键词列表。
视觉模型可能识别出的标签通常是英文名词（如 'car', 'pillar', 'tree', 'building', 'cube' 等）。
请给出可能的同义词或相关词。

用户指令："{instruction}"

要求：
1. 只输出一个 Python 字符串列表。
2. 不要包含任何解释。
3. 如果指令中包含颜色（如红色），请同时输出带颜色和不带颜色的词（如 'red pillar' 和 'pillar'）。

示例：
输入："找到红色的车" -> 输出：['red car', 'car', 'vehicle']
输入："飞向那个柱子" -> 输出：['pillar', 'column', 'pole', 'cube']

请输出：
"""
        response = self.ask(prompt, sys_prompt_override="你是一个关键词提取助手。")
        try:
            cleaned_text = response.replace("```python", "").replace("```", "").strip()
            keywords = ast.literal_eval(cleaned_text)
            if not isinstance(keywords, list):
                keywords = []
        except Exception as e:
            self.logger.warning(f"关键词解析失败 ({e})，将使用默认关键词。")
            keywords = ['object']

        self.logger.info(f"自动提取的目标关键词: {keywords}")
        return keywords

    def perceive_and_show(self, step_count):
        self.logger.info(f"--- [Step {step_count}: 视觉感知] ---")
        img = self.aw.get_image()
        obj_name_list = self.aw.get_objects(img)
        phrases, final_obj_list, annotated_frame = self.aw.ob_objects(obj_name_list)

        if annotated_frame is not None:
            cv2.imshow(self.window_name, annotated_frame)
            cv2.waitKey(1)

            # 保存图片到任务专属的 images 文件夹
            timestamp = datetime.datetime.now().strftime("%H%M%S")
            img_filename = f"step_{step_count:03d}_{timestamp}.jpg"
            save_path = os.path.join(self.img_dir, img_filename)
            cv2.imwrite(save_path, annotated_frame)

        ob_for_llm = []
        if final_obj_list:
            for obj in final_obj_list:
                ob_for_llm.append({
                    "name": obj[0],
                    "dist_val": obj[1],
                    "desc": f"name={obj[0]}, dist={obj[1]:.2f}m, angle={obj[3]:.1f}°"
                })

        obs_desc = [item["desc"] for item in ob_for_llm]
        self.logger.info(f"观测结果: {obs_desc}")
        return ob_for_llm

    def build_step_prompt(self, instruction, ob_for_llm, drone_pose, target_keywords):
        try:
            landed_state = self.aw.client.getMultirotorState().landed_state
            is_on_ground = (landed_state == 0)
        except Exception:
            is_on_ground = abs(drone_pose[2]) < 1.0

        target_seen = False
        current_min_dist = 999.0

        for item in ob_for_llm:
            item_name = item['name'].lower()
            for kw in target_keywords:
                if kw.lower() in item_name:
                    target_seen = True
                    if item['dist_val'] < current_min_dist:
                        current_min_dist = item['dist_val']
                    break

        warning_msg = ""
        if target_seen:
            self.last_target_distance = current_min_dist
            self.target_lost_counter = 0
            self.logger.info(f"目标锁定 (匹配 {target_keywords}): {current_min_dist:.2f}m")
        else:
            self.target_lost_counter += 1
            self.logger.info(f"目标丢失! 上次距离: {self.last_target_distance:.2f}m")
            if self.last_target_distance < 3.0:
                warning_msg = (
                    f"【严重警告】目标丢失，但上一轮距离仅 {self.last_target_distance:.2f} 米。"
                    "极可能是飞太近导致视野盲区。禁止旋转！请执行 `aw.back(1)` 后退观察。"
                )

        strategy_list = []
        if is_on_ground:
            strategy_list.append("【状态: 地面】必须先起飞 `aw.takeoff()`。")
        elif warning_msg:
            strategy_list.append(warning_msg)
        elif not target_seen:
            strategy_list.append(f"视野中未检测到符合 {target_keywords} 的目标。请执行 `aw.turn(30)` 搜索。")
        else:
            if current_min_dist > 2.0:
                strategy_list.append(
                    f"发现目标！距离 {current_min_dist:.2f}米。请使用 `aw.fly_by_angle_distance(angle, dist)` 接近。")
                strategy_list.append(f"注意：不要飞超过 {LOOP_INTERVAL} 秒的路程。")
            else:
                strategy_list.append(f"【到达】目标距离 {current_min_dist:.2f}米 (<2m)。")
                strategy_list.append("请执行 `aw.land()` 降落。")

        obs_str = [item["desc"] for item in ob_for_llm]
        strategy_str = "\n".join(strategy_list)

        prompt = f"""
【当前状态】
- 无人机位姿: {drone_pose}
- 视觉观测: {obs_str}
- 飞行状态: {"【在地面】" if is_on_ground else "【在空中】"}
- 目标关键词: {target_keywords}

【总任务】
{instruction}

【决策策略】
{strategy_str}

【API 文档】
- aw.takeoff()
- aw.turn(angle)
- aw.fly_by_angle_distance(angle, dist)
- aw.back(dist)
- aw.land()

【要求】
1. 只输出 Python 代码。
"""
        return prompt

    def run_autonomous_loop(self, main_instruction):
        step = 0
        try:
            cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
            self.logger.info(f"收到任务: {main_instruction}")

            target_keywords = self.analyze_instruction(main_instruction)
            if not target_keywords:
                self.logger.warning("未提取到关键词，将使用默认 'object'")
                target_keywords = ['object']

            while True:
                step += 1
                loop_start_time = time.time()
                self.logger.info(f"=== Loop {step} ===")

                drone_pose = self.aw.get_drone_position()
                ob_for_llm = self.perceive_and_show(step)

                prompt = self.build_step_prompt(main_instruction, ob_for_llm, drone_pose, target_keywords)

                cv2.waitKey(1)
                response = self.ask(prompt)
                cv2.waitKey(1)

                code = self.extract_python_code(response)

                if code:
                    self.logger.info(f"执行代码:\n{code}")
                    try:
                        exec_globals = {"aw": self.aw, "time": time, "math": sys.modules['math']}
                        exec(code, exec_globals, {})
                        self.logger.info("执行完毕")
                    except Exception as e:
                        self.logger.error(f"代码执行异常: {e}")
                else:
                    self.logger.warning("模型未生成代码")

                elapsed = time.time() - loop_start_time
                wait_time = LOOP_INTERVAL - elapsed

                if wait_time > 0:
                    end_wait_time = time.time() + wait_time
                    while time.time() < end_wait_time:
                        cv2.waitKey(50)
                else:
                    cv2.waitKey(1)

        except KeyboardInterrupt:
            self.logger.info("用户终止任务")
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    agent = ErnieAirSim()
    instr = input("请输入总任务指令：")
    agent.run_autonomous_loop(instr)