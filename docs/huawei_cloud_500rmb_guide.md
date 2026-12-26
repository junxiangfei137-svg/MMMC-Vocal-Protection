# 500 元华为云代金券精算实战指南（GPU 训练 + 系统上线部署）

针对本大作业（选题 `A068`），500 元华为云代金券同时承担 **模型 GPU 训练** 与 **线上 Web 服务部署（10分）** 两项任务。按以下策略操作，**总花费可严格控制在 ¥120 ~ ¥180 以内**，预留超 300 元安全余量！

---

## 一、 经费预算精算表（总计约 ¥135 / ¥500）

| 阶段 | 推荐华为云规格 | 计费模式 | 预计单价 | 预计使用时长 | 预计消耗代金券 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1. 模型训练与实验跑表** | GPU 加速型 `pi2.2xlarge.4`（8核 32GB + **1× NVIDIA T4 16GB**） | **按需计费** | ~¥11.5 / 小时 | 约 7~8 小时 | **~¥90** |
| **2. 云端部署联调与测试** | 同上实例（或通用计算型 `s6.large.2` 2核 4GB CPU 实例） | **按需计费** | ¥0.35 ~ ¥11.5 / 小时 | 约 2 小时 | **~¥15** |
| **3. 12.22 验收答辩在线演示** | 开启上述实例供现场公网访问（验收完立即释放或关机不收费） | **按需计费** | ~¥11.5 / 小时 | 约 2~3 小时 | **~¥30** |

> [!CAUTION]
> **防烧钱铁律**：购买华为云 GPU ECS 时务必选择 **“按需计费”**（切勿包月！包月直接扣完 2000+ 元！）。每次训练跑完下载好权重与图表后，在华为云控制台点击 **“关机”并勾选“关机后不收费（停止计费）”**，或备份完 `checkpoints/` 与 `outputs/` 后释放 GPU 实例！

---

## 二、 华为云购买与安全组配置（5 分钟）

1. 登录华为云控制台 → **弹性云服务器 ECS** → **购买弹性云服务器**：
   - **计费模式**：按需计费
   - **区域**：华北-北京四（或代金券支持区域）
   - **规格**：GPU 加速型 → `pi2.2xlarge.4`（NVIDIA T4 16GB 显存）
   - **镜像**：公共镜像 → `Ubuntu 22.04 Server 64bit (with GPU Driver / CUDA)`（若选普通 Ubuntu 镜像，可在系统内一键装驱动，建议直接选预装 NVIDIA CUDA 驱动的官方镜像）
   - **弹性公网 IP**：现在购买 → **按流量计费**（带宽拉到 `5~10 Mbps` 即可，按流量每 GB 仅 ¥0.8，极省钱！）
2. **开放 8000 端口（必做，否则前端公网打不开）**：
   - 进入实例详情 → **安全组** → **配置规则** → **入方向规则** → **添加规则**：
   - 协议端口：`TCP: 8000`，源地址：`0.0.0.0/0`，描述：`MMMC Web Frontend`。

---

## 三、 云端一键训练、跑实验与部署命令

通过 SSH（如 VS Code Remote-SSH 或终端 `ssh root@<公网IP>`）连接服务器并上传本项目文件夹后，依次执行：

```bash
# 1. 一键换华为云国内源、装依赖并下载 MUSDB18 数据集
bash deploy/huawei_cloud_setup.sh

# 2. 训练原论文标准版 MMMC（自动生成显存峰值与单轮耗时报告 checkpoints/resource_profile_standard.json）
python3 scripts/train.py --data-dir data/musdb18_hq --mode standard --epochs 20 --amp

# 3. 训练 +15分加分项改进版 Robust-MMMC（EOT 真实音乐信道模拟 + 隐空间特征排斥损失）
python3 scripts/train.py --data-dir data/musdb18_hq --mode robust --epochs 20 --amp

# 4. 一键跑出论文 Table 2 五组损失消融实验报告 (outputs/table2_ablation.md)
python3 scripts/run_ablation.py --data-dir data/musdb18_hq --epochs 10

# 5. 一键跑出论文 Table 1 + Figure 2 频谱图 + 加分项信道鲁棒对比表 (outputs/)
python3 scripts/evaluate_all.py --data-dir data/musdb18_hq

# 6. 启动华为云公网 Web 防御工作台（方式 A：直接守护进程启动）
nohup python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000 > server.log 2>&1 &

# （方式 B：若服务器已装 Docker，也可一键容器化部署）
# docker compose up -d --build
```

启动后，在本地浏览器直接访问 `http://<你的华为云弹性公网IP>:8000`，即可打开完整的 **My Music My Choice 歌声抗克隆主动防御工作台** 进行验收演示与录屏！
