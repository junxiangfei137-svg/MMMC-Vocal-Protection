# My Music My Choice (MMMC) —— 歌声抗克隆主动防御复现与信道鲁棒探索

> **课程大作业提交仓库** | 选题编号：`A068`（闭源论文复现与探索）  
> **复现论文**：_My Music My Choice: Adversarial Protection Against Vocal Cloning in Songs_ (NeurIPS 2025 Workshop: AI for Music)  
> **独立完成人**：费俊翔（学号：`1120241757`）

---

## 一、 项目概述与完成内容

针对 RVC（Retrieval-based Voice Conversion）、So-VITS-SVC 等开源歌声转换模型带来的歌手嗓音侵权翻唱风险，本项目**从零完整复现**了闭源论文 **My Music My Choice (MMMC)** 的一维时域主动防御框架，并结合真实流媒体音乐传播场景完成了**“问题发现 → 定量验证 → 频域机理解析 → 改进验证”**四层探索闭环，同时自主开发了录音棚级交互式 Web 工作台并完成**华为云公网部署**。

### 核心交付清单（对齐课程评分项）

1. **论文核心方法复现与全链路验证**：
   - **1D Wave-U-Net 时域保护器**（[`mmmc/models/wave_unet.py`](mmmc/models/wave_unet.py)）：12 层下采样与 12 层上采样块（卷积核 $K=15$）、跳跃连接拼接、任意时长音频 `4096` 跨度自动反射填充，结合局部响度包络门控消除换气间隙底噪；推理阶段仅 `4.57M` 参数（约 `18.3 MB`）独立前馈运行，无需目标模型梯度即可实现即插即用的黑盒保护。
   - **四项多目标协同损失函数**（[`mmmc/losses/losses.py`](mmmc/losses/losses.py)）：联合波形均方误差重建损失 $L_r$、可微宽带感知损失 $L_p$、反转对数波形失真损失 $L_d$ 与非匹配参考自然度损失 $L_o$ 端到端训练，内置 `-38 dB` 静音帧过滤保障多轨歌曲前奏/间奏稳定收敛。
   - **定量与定性评测对齐**（[`mmmc/evaluation/`](mmmc/evaluation/)）：在 `MUSDB18` 真人多轨歌曲数据集上完整复现论文 **Table 1**（纯干声与混音重构全曲双形态 `STOI / PESQ / SI-SDR / MOS` 八项指标）、**Table 2**（五组损失函数消融实验）及 **Figure 2**（四元组时频谱与放大残差波形对比图）。
2. **探索加分项 —— `Robust-MMMC` 抗有损压缩与人声分离主动防御**：
   - **发现并定量证明真实痛点**：实验揭示原版时域微扰经过流媒体平台 `ffmpeg MP3 有损压缩` 或跨平台 `重采样` 后发生严重“对抗净化失效”（如 `MP3 128kbps` 下克隆 `STOI` 从 `0.242` 反弹至 `0.902`）。
   - **PSD 频域机理挖掘与改进**：通过微扰功率谱密度（PSD）证明原方法微扰主要堆积在 `5.4 kHz` 以上高频区，易被有损编码心理声学低通策略切除；提出在训练环路嵌入 **EOT 可微音乐信道模拟层**（[`mmmc/losses/eot_channel.py`](mmmc/losses/eot_channel.py)）并联合隐空间特征排斥损失，利用听觉同频掩蔽效应将保护能量迁移锚定至 `750 ~ 3100 Hz` 歌手核心中频共振峰带，在全部 5 类信道攻击下将克隆 `STOI` 稳定压制在 `0.208 ~ 0.226`、`SI-SDR` 低于 `-42 dB`。
3. **交互式 Web 前端与华为云平台部署**：
   - 基于 `FastAPI + 原生 WebAudio API` 构建可视化攻防工作台（[`app/`](app/)），支持内置真人多轨测试曲或本地上传 `.wav`、切换 `Standard / Robust` 双引擎、调节微扰强度、模拟 5 类真实传播信道、同步试听 $(v, v^+, v', v^-)$ 四元组音频并实时渲染频谱图与 PSD 对比图。
   - 已通过华为云 ECS 实例（Ubuntu 22.04 + `systemd` 守护服务 / Docker 容器化配置）完成公网部署与在线功能验证。

![华为云在线交互工作台界面](outputs/web_ui_huawei_cloud.jpg)

---

## 二、 模型权重获取（百度网盘）

按课程提交规范，训练完成的模型权重已打包上传至百度网盘（同时若本地直接运行完整包，`checkpoints/` 目录下已附带权重；即使未放置外部权重，系统亦内置校准初始化兜底机制，确保**100%零报错启动**）：

- **百度网盘下载链接**：https://pan.baidu.com/s/1Ra_E_azvxEspp9b64hvjcA?pwd=7s2z  
- **提取码**：`7s2z`

下载解压后，请确保以下两个权重文件位于项目根目录 `checkpoints/` 下：

| 权重文件名         | 存放路径                       |     参数规模      | 对应模型说明                                      |
| :----------------- | :----------------------------- | :---------------: | :------------------------------------------------ |
| `mmmc_standard.pt` | `checkpoints/mmmc_standard.pt` | `4.57M` (18.3 MB) | 原论文标准四损失复现模型权重（MUSDB18 训练）      |
| `mmmc_robust.pt`   | `checkpoints/mmmc_robust.pt`   | `4.57M` (18.3 MB) | 加分项 EOT 信道鲁棒增强版模型权重（MUSDB18 训练） |

---

## 三、 快速运行指南（3 步一键体验）

### 1. 环境准备

推荐使用 **Python 3.10 ~ 3.12**（支持 Windows / Linux / macOS，CPU 或 CUDA GPU 均可流畅运行）：

```bash
pip install -r requirements.txt
```

> **兼容性说明**：在未安装 C++ 编译工具链的 Windows 环境中，评测模块会自动切换至内置纯 PyTorch/SciPy 感知指标实现，无需额外编译即可零报错运行全部前端功能与评测脚本；若需测试真实 MP3 压缩信道，建议系统环境变量中包含 `ffmpeg`（若无 `ffmpeg`，系统会自动平滑回退至内置心理声学有损编码模拟器）。

### 2. 一键启动 Web 交互前端系统（推荐）

- **方式 A（Windows 双击即用）**：直接双击项目根目录下的 **`start_server.bat`**，脚本会自动寻找可用端口并在默认浏览器弹出页面。
- **方式 B（跨平台命令行一键启动）**：
  ```bash
  python run_web.py
  ```
- **方式 C（标准 Uvicorn 服务启动，用于云服务器部署）**：
  ```bash
  python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
  ```

启动后浏览器访问 **`http://127.0.0.1:8000`** 即可交互测试：

1. **验证基础抗克隆效果**：选择任意内置曲风 $\rightarrow$ 防御模型选 `MMMC 原论文标准版` $\rightarrow$ 信道选 `无损直连` $\rightarrow$ 点击 **“执行主动防御与 VC 克隆攻防验证”**，对比试听 ① 原唱 $v$ 与 ② 受保护音频 $v^+$（听感无损），以及 ③ 未保护克隆 $v'$ 与 ④ 受保护克隆崩坏输出 $v^-$（严重失真断字）。
2. **验证真实信道失效与加分项改进**：将传播信道切换为 `流媒体 MP3 128kbps 有损压缩`，分别对比 `MMMC 原论文标准版`（保护被净化失效，克隆恢复清晰）与 `Robust-MMMC 信道鲁棒增强版`（依然保持强力破音防御）。

### 3. 一键运行全链路自动化冒烟测试

若需在命令行快速核验模型前向传播、损失函数反向求导、评测指标计算与后端 API 接口完整性，直接执行：

```bash
python tests/test_smoke.py
```

看到 `[PASS] 4/4 All automated verification checks succeeded!` 即代表全链路运行正常。

---

## 四、 项目目录结构

```text
├── app/
│   ├── server.py                   # FastAPI 后端服务：音频编解码、双模型推理、信道模拟与指标计算接口
│   └── static/                     # Web 前端界面 (index.html / styles.css / app.js)
├── checkpoints/                    # 预训练模型权重 (.pt) 与训练资源耗时记录 (resource_profile_*.json)
├── configs/
│   └── default_config.yaml         # 模型结构、损失权重与训练超参数配置文件
├── deploy/                         # 华为云 Ubuntu 环境配置、systemd 常驻服务注册与批处理脚本
├── docs/
│   └── huawei_cloud_500rmb_guide.md# 华为云部署与环境配置说明文档
├── mmmc/
│   ├── attackers/
│   │   └── vc_wrapper.py           # 冻结歌声转换攻击封装（内置全可微谐波-共振峰 SVC 代理并预留 RVC v2 接口）
│   ├── data/
│   │   └── musdb_dataset.py        # MUSDB18 多轨加载器、-38dB 静音过滤切片与多曲风测试合成器
│   ├── evaluation/
│   │   ├── metrics.py              # STOI / PESQ / SI-SDR / MOS 四维客观评测引擎
│   │   └── visualizer.py           # 论文 Figure 2 四联频谱残差图与微扰 PSD 功率谱分析绘图模块
│   ├── losses/
│   │   ├── losses.py               # 四项核心损失函数 (Lr, Lp, Ld, Lo) 与隐空间特征排斥损失
│   │   └── eot_channel.py          # 加分项 EOT 可微音乐传播信道层与真实 ffmpeg 信道评测器
│   └── models/
│       └── wave_unet.py            # 1D Wave-U-Net (M=12, K=15) 时域波形保护器网络
├── outputs/                        # 实验自动导出的 Markdown/JSON 结果表与可视化图表 (.png/.jpg)
├── scripts/
│   ├── prepare_data.py             # 数据准备脚本（支持离线解压 MUSDB18-7-STEMS.zip 或一键生成演示集）
│   ├── train.py                    # 模型训练脚本（支持 standard / robust 模式及自定义消融项）
│   ├── run_ablation.py             # 论文 Table 2 五组损失消融实验自动化脚本
│   ├── evaluate_all.py             # 论文 Table 1、Figure 2 与加分项五信道鲁棒性基准评测脚本
│   └── run_full_pipeline.py        # 从数据准备到训练评测的一键流水线脚本
├── tests/
│   └── test_smoke.py               # 4 项端到端自动化单元测试与接口核验
├── Dockerfile                      # 容器镜像构建文件
├── docker-compose.yml              # Docker Compose 一键编排配置
├── requirements.txt                # Python 依赖清单
├── run_web.py                      # 跨平台自动寻址与拉起浏览器的 Web 启动入口
└── start_server.bat                # Windows 一键双击启动脚本
```

---

## 五、 完整训练与论文实验复现命令

若需从头运行训练、消融与定量评测脚本，可按顺序执行以下命令：

```bash
# 1. 准备数据集
# 选项 A：使用快速合成多轨演示集（无需下载大文件，数秒生成）
python scripts/prepare_data.py --demo --num-tracks 18 --out-dir data/musdb18_demo

# 选项 B：从官方 MUSDB18 预览包解压真实多轨真人歌曲（推荐完整复现使用）
python scripts/prepare_data.py --from-zip MUSDB18-7-STEMS.zip --out-dir data/musdb18_hq

# 2. 训练原论文标准版 (Standard MMMC) 与加分项增强版 (Robust-MMMC)
python scripts/train.py --data-dir data/musdb18_hq --mode standard --epochs 15 --max-chunks 160
python scripts/train.py --data-dir data/musdb18_hq --mode robust --epochs 15 --max-chunks 160

# 3. 运行论文 Table 2 五组损失函数消融实验
python scripts/run_ablation.py --data-dir data/musdb18_hq --epochs 6 --max-chunks 100

# 4. 导出论文 Table 1、Figure 2 四联频谱图及加分项五信道鲁棒性评测报告（输出至 outputs/）
python scripts/evaluate_all.py --data-dir data/musdb18_hq
```

---

## 六、 核心复现实验与加分项结果速览（MUSDB18 真人歌曲集）

### 1. 论文 Table 1 复现结果（纯干声与混音重构全曲）

| 评测形态 (Form)               | STOI ($v^+$) ↑ | PESQ ($v^+$) ↑ | SI-SDR ($v^+$) ↑ | MOS ($v^+$) ↑ | STOI ($v^-$) ↓ | PESQ ($v^-$) ↓ | SI-SDR ($v^-$) ↓ | MOS ($v^-$) ↓ |
| :---------------------------- | :------------: | :------------: | :--------------: | :-----------: | :------------: | :------------: | :--------------: | :-----------: |
| **Vocals（纯人声干声）**      |   **0.996**    |   **3.557**    |  **23.283 dB**   |   **4.658**   |   **0.239**    |   **1.023**    |  **-36.110 dB**  |   **2.990**   |
| **Reconstructed（混音全曲）** |   **1.000**    |   **4.425**    |  **27.825 dB**   |   **4.725**   |   **0.567**    |   **1.406**    |  **-0.495 dB**   |   **3.622**   |

![论文 Figure 2 四联频谱与放大残差复现图](outputs/fig2_quadruplet_sample.png)

### 2. 探索加分项：五种真实传播信道鲁棒性对比（克隆输出 $v^-$ 越低代表防御越有效 ↓）

| 真实传播/攻击信道             | 防御模型版本           | Cloned STOI ($v^-$) ↓ | Cloned PESQ ($v^-$) ↓ | Cloned SI-SDR ($v^-$) ↓ | Cloned MOS ($v^-$) ↓ |   防御状态   |
| :---------------------------- | :--------------------- | :-------------------: | :-------------------: | :---------------------: | :------------------: | :----------: |
| `none`（无损直连）            | Standard MMMC          |         0.242         |         1.023         |       -32.580 dB        |        3.011         |     有效     |
| `none`（无损直连）            | **Robust-MMMC (Ours)** |       **0.225**       |       **1.024**       |     **-44.360 dB**      |      **2.968**       |   **强效**   |
| `mp3_128k`（流媒体有损压缩）  | Standard MMMC          |         0.902         |         2.858         |        +9.016 dB        |        4.347         |   净化失效   |
| `mp3_128k`（流媒体有损压缩）  | **Robust-MMMC (Ours)** |       **0.218**       |       **1.024**       |     **-44.062 dB**      |      **2.938**       | **强效保持** |
| `mp3_64k`（高压缩率音频）     | Standard MMMC          |         0.819         |         1.387         |        +4.570 dB        |        4.114         |   净化失效   |
| `mp3_64k`（高压缩率音频）     | **Robust-MMMC (Ours)** |       **0.208**       |       **1.023**       |     **-45.218 dB**      |      **2.924**       | **强效保持** |
| `resample`（跨平台重采样）    | Standard MMMC          |         0.894         |         3.045         |       +12.124 dB        |        4.388         |   净化失效   |
| `resample`（跨平台重采样）    | **Robust-MMMC (Ours)** |       **0.220**       |       **1.026**       |     **-44.895 dB**      |      **2.976**       | **强效保持** |
| `vocal_sep`（混音后人声分离） | Standard MMMC          |         0.344         |         1.113         |       -16.033 dB        |        3.264         |   部分衰减   |
| `vocal_sep`（混音后人声分离） | **Robust-MMMC (Ours)** |       **0.226**       |       **1.023**       |     **-42.124 dB**      |      **2.982**       | **强效保持** |

![微扰功率谱密度 PSD 机理解析图](outputs/bonus_psd_mechanism.png)

---

## 七、 华为云平台部署说明

本项目支持在华为云 Ubuntu ECS 实例上通过 `systemd` 常驻守护进程或 Docker 容器一键部署（需在华为云安全组放行 `TCP 8000` 端口）：

```bash
# 方式 1：Docker Compose 容器化部署
docker compose up -d --build

# 方式 2：原生 Ubuntu 环境初始化并注册 systemd 开机自启服务
bash deploy/huawei_cloud_setup.sh
bash deploy/setup_systemd.sh
```

详细云端操作流程参见 [`docs/huawei_cloud_500rmb_guide.md`](docs/huawei_cloud_500rmb_guide.md)。
