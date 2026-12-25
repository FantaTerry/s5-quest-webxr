# S5 · Quest 3 浏览器仿真

入口是 `s5_carry/quest.cmd`。本包保留 WebXR 页面、双手映射、MuJoCo 场景、模拟三相机、测试及合成手柄回放。方案第一版的实机后端计划接 EDG。本包只运行仿真，未接 EDG，也未附原厂库和历史采集记录。模拟位姿、夹爪开度、力和接触值均不可直接用于实机。

## 准备

解到新空目录。将 [XRToolKit](https://github.com/Dongqiao6/XRToolKit.git) 的独立检出放在同级，保留原名。检查结构为 `s5_carry/`、`XRToolKit/`、`quest_s5_lab/`、`quest_s5_shelf/`、`jaka_s5_sim/` 等并列。无需再解压其他仿真包或移动网格文件。若已有修改，单独检出，不覆盖原工作目录。

- 核验提交为 `25994704d61a4282164073abdf037cdfc082b09d`。只依赖 `XRToolKit/VR_safe/src/vr_safe_teleop/vr_safe_teleop/` 内的 `__init__.py`、`quest_source.py`、`teleop_core.py`、`xrt_adapter.py`。
- 本地复核环境为 Windows、Python 3.10.10、NumPy 2.2.6、SciPy 1.15.3、MuJoCo 3.4.0、pygame 2.6.1、opencv-python 4.13.0.92、Pillow 11.3.0、typing_extensions 4.15.0。浏览器仿真使用 OpenGL。请让当前 Python 环境使用上述依赖及其传递依赖。
- 下列命令从解压目录运行。用已有的授权本地 Git 副本时，可在空目录里用 `git clone --no-checkout 本地副本路径 XRToolKit` 和 `git -C XRToolKit checkout --detach 25994704d61a4282164073abdf037cdfc082b09d` 创建独立检出。

## 离线复验

以下命令无需接头显、启服务或连接机器人。合成回放会生成或刷新本次目录下的 `s5_carry/results/press/direct_0.jsonl`。

```powershell
python -B -X utf8 -m unittest s5_carry.test_trial s5_carry.test_kin
python -B -X utf8 -m s5_carry.demo press
python -B -X utf8 -m s5_carry.demo --replay s5_carry/results/press/direct_0.jsonl
```

本次同机对照为 12 项测试通过，回放输出 `identical 908 frames`。这条回放读取的是 demo 生成的合成记录，不能把头显录制日志直接代入。本次还检查了页面与脚本路由、网格和模拟相机初始化，未进行实际浏览器、USB、头显或实机验收。

## 交互与程序入口

- 电脑试操用 `s5_carry/start.cmd`。默认 press 模式固定夹爪开度，空格配合 WASD 和 Q/E 平移，空格配合 C/G 聚拢或分开。用 T 查看示教偏差。
- Quest 3 试操用 `s5_carry/quest.cmd`。需可用的 adb、已经授权的 USB 头显和支持 WebXR 的 Quest 浏览器。程序在电脑回环地址 `127.0.0.1:8727` 启动仿真，通过 adb reverse 映射同一端口。保留窗口，结束时 Ctrl+C。侧握各自接管，松手后重新锚定。两只手柄需保持有效跟踪。
- 输入沿 `s5_carry/xr_input.js`、`s5_carry/usb_xr.py`、`s5_carry/trial.py` 进入仿真。相对映射查 `quest_s5_shelf/control.py` 和 `quest_s5_lab/pair_input.py`。观测与目标字段见 `s5_carry/bridge.py`，合成回放见 `s5_carry/demo.py`。相关目录仅包含本入口所需的原文件子集。
