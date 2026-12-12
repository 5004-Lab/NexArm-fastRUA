# 在 GPU 主机提供 NexArm 工作台

这个部署分支与原工作台 `8766` 的 Fast-RUA 版本 `22de398` 配套。两个 Git 仓库各自使用 `deploy/console-13005` 分支。在 GPU 主机上将 [nexarm-console](https://github.com/5004-Lab/nexarm-console/tree/deploy/console-13005) 与本仓库放在同一个父目录下，保留各自的仓库名。

## 功能和依赖

| 功能 | 运行位置 |
| --- | --- |
| 首页、运动遥测、数据采集、动作组、三维模型 | GPU 主机的 `nexarm-console/dist` |
| 真机、标定、仿真、强化学习页面 | GPU 主机的 `NexArm-fastRUA/nexarm_fastrua/web` |
| LIBERO 与强化学习接口 | GPU 主机回环地址的 `18881` 端口 |
| 实时状态、控制、相机、历史、标定、真机任务与录像 | 经原工作台 `8766` 访问连接设备的主机 |

原机仍持有唯一的串口服务和运行记录。不要在 GPU 主机上重复启动硬件控制进程。原机离线时，GPU 主机仍可提供页面和已启动的仿真服务。设备接口会报告离线。恢复后重新加载设备页面即可获取原机当前的会话。

## 安装

1. 在 `nexarm-console` 目录使用与原站一致的 `dist`，或用当前分支的 `npm ci` 和 `npm run build` 构建。构建需要能够下载指定版本的 URDF 和网格。检查 `dist/index.html`、`dist/assets/` 和 `dist/model/`。
2. 在 `NexArm-fastRUA` 下使用带 aiohttp 的 Python 3.12 环境。原 GPU 推理环境已有该依赖时可直接使用。独立环境可运行 `python -m pip install 'aiohttp>=3.12,<4'`。
3. 初始化登录校验文件。按提示输入原站 `nexarm` 的高强度随机口令。只在仓库外保存校验摘要。两端须使用相同的用户名和密码。登录采用 HTTP Basic，浏览器到 GPU 和 GPU 到原站的 HTTP 流量未加密，仅限可信内网。

```bash
install -d -m 700 ~/.config/nexarm-13005
python scripts/run_gpu_console.py --init --verifier ~/.config/nexarm-13005/console.sha256
```

4. 把服务示例中的两个演示地址分别换成 GPU 和机械臂主机的内网 IPv4 地址，并按实际安装位置修改工作路径和 Python 路径。工作台校验请求的主机、端口、来源及会话，因此应使用配置的地址访问。

```bash
install -d ~/.config/systemd/user
install -m 600 deploy/nexarm-gpu-console.service.example ~/.config/systemd/user/nexarm-gpu-console.service
${EDITOR:-vi} ~/.config/systemd/user/nexarm-gpu-console.service
systemctl --user daemon-reload
systemctl --user enable --now nexarm-gpu-console.service
systemctl --user status nexarm-gpu-console.service
```

服务随 systemd 用户管理器启动，异常退出后等待 5 秒重启。若该账号未启用 linger，主机重启后须有用户会话才能启动用户服务。

## 验证与停用

在可信内网中访问配置的 GPU 地址和端口 `13005`。以下命令中的 `GPU_IP` 应替换为实际地址。省略密码时 curl 会提示输入。无凭据应返回 401，认证后首页和设备状态应返回 200。不要通过发送运动请求来检查连通性。

```bash
curl --noproxy '*' -I http://GPU_IP:13005/
curl --noproxy '*' -u nexarm -I http://GPU_IP:13005/
curl --noproxy '*' -u nexarm http://GPU_IP:13005/api/state
curl --noproxy '*' -u nexarm http://GPU_IP:13005/fastrua/api/sim/status
python -m pytest -q tests/test_gpu_console.py
```

单元测试只使用临时的回环服务。停用时先确认控制台空闲，再执行 `systemctl --user disable --now nexarm-gpu-console.service`。原站和 GPU 推理、仿真服务独立运行。
