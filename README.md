# S5 · Quest 3 WebXR 双臂仿真

**[第一人称融合视野](s5_carry/spatial/README.md)** 通过 `s5_carry/spatial/start.cmd` 或 `s5_carry/spatial/quest.cmd` 进入。统一显示三机视频、顶视深度点、关节模型、双手请求和腕力。默认提供明确标注的离线合成样例，也支持本地回放目录。仓库不含现场记录和实机执行接口。

入口为 `s5_carry/quest.cmd`。仓库包含浏览器输入、双手映射、仿真和合成回放代码。模型与 XRToolKit 需按下文补齐。这里没有 EDG 实机控制、相机实拍或历史操作记录。

## 组装

1. 在新检出目录根部解压组内补件 `Quest3_WebXR_assets.zip`，保留原路径。检查 `jaka_s5_sim/models/mobile_kinematic.xml` 和 `unified_mm/assets/jaka/models/mobile_kinematic.xml` 都存在。两套网格分别由不同模块加载，不合并目录。
2. 在同一根目录解压 `XRToolKit_2599470_Quest4.zip`。也可以单独检出 [XRToolKit](https://github.com/Dongqiao6/XRToolKit.git) 到 `XRToolKit/`，固定提交 `25994704d61a4282164073abdf037cdfc082b09d`。两种方式任选其一。完成后 `XRToolKit/` 和 `s5_carry/` 并列。四个依赖文件的名称和测试环境见 [START_Quest.md](START_Quest.md)。
3. 准备 Python 3.10 环境和可用的 OpenGL。复核版本为 NumPy 2.2.6、SciPy 1.15.3、MuJoCo 3.4.0、pygame 2.6.1、opencv-python 4.13.0.92、Pillow 11.3.0、typing_extensions 4.15.0。所有命令从仓库根目录运行。

## 离线验证

```powershell
python -B -X utf8 -m unittest s5_carry.test_trial s5_carry.test_kin
python -B -X utf8 -m s5_carry.demo press
python -B -X utf8 -m s5_carry.demo --replay s5_carry/results/press/direct_0.jsonl
```

同机基准为 12 项测试通过、908 帧合成回放完全一致。第二条命令会刷新合成记录。仅做仿真可使用 `s5_carry/start.cmd`，使用 Quest 3 需已授权的 USB 头显、adb 和 WebXR 浏览器。操作和映射入口见 [START_Quest.md](START_Quest.md)。模型、XRToolKit、设备数据和生成记录保留在本地。
